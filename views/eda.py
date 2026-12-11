"""Halaman Eksplorasi Data (EDA) interaktif dengan filter dan visualisasi Plotly."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.risk import format_id_int, format_id_num, format_id_pct
from src.eda_utils import apply_eda_filters, load_eda_dataframe
from views.icons import card_heading
from views.ui_components import (
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_SKY,
    COLOR_STROKE,
    render_footer,
    render_page_header,
    render_topbar,
    style_plotly_fig,
)

CATEGORY_LABELS = {
    "gender": "Jenis Kelamin",
    "hypertension": "Riwayat Hipertensi (0 = Tidak, 1 = Ya)",
    "heart_disease": "Riwayat Penyakit Jantung (0 = Tidak, 1 = Ya)",
    "ever_married": "Status Pernikahan",
    "work_type": "Jenis Pekerjaan",
    "Residence_type": "Tipe Tempat Tinggal",
    "smoking_status": "Status Merokok",
}


def render() -> None:
    render_topbar()
    render_page_header(
        "Eksplorasi",
        "Data (EDA)",
        "Pahami distribusi pasien, ketidakseimbangan kelas, dan pola risiko di balik prediksi.",
        icon="bar-chart",
        accent="#0284C7",
    )

    df_all = load_eda_dataframe()

    # Panel Filter Interaktif
    with st.container(border=True):
        st.markdown(card_heading("Filter Interaktif", "sliders", accent="#0284C7"), unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns([1.5, 1, 1, 1.2])
        with f1:
            age_range = st.slider(
                "Rentang Usia (Tahun)",
                min_value=0,
                max_value=82,
                value=(0, 82),
            )
        with f2:
            gender_opt = st.selectbox("Jenis Kelamin", ["Semua", "Male", "Female"])
        with f3:
            hyp_opt = st.selectbox(
                "Hipertensi",
                ["Semua", "Ya (1)", "Tidak (0)"],
            )
        with f4:
            smoke_opt = st.multiselect(
                "Status Merokok",
                options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                default=[],
                placeholder="Semua status merokok",
            )

    filters = {
        "age_min": age_range[0],
        "age_max": age_range[1],
        "gender": gender_opt,
        "hypertension": 1 if hyp_opt == "Ya (1)" else (0 if hyp_opt == "Tidak (0)" else "Semua"),
        "smoking_status": smoke_opt,
    }
    df = apply_eda_filters(df_all, filters)

    if df.empty:
        st.warning("Tidak ada pasien yang cocok dengan kombinasi filter saat ini. Longgarkan filter untuk melihat grafik.")
        render_footer()
        return

    # KPI ringkas hasil filter
    m1, m2, m3, m4 = st.columns(4)
    stroke_n = int((df["stroke"] == 1).sum())
    stroke_pct = round(stroke_n / len(df) * 100, 2)
    m1.metric("Pasien Terfilter", format_id_int(len(df)))
    m2.metric("Kasus Stroke", format_id_int(stroke_n), delta=format_id_pct(stroke_pct, 2), delta_color="off")
    m3.metric("Rata-rata Usia", f"{format_id_num(df['age'].mean(), 1)} thn")
    m4.metric("Rata-rata Glukosa", f"{format_id_num(df['avg_glucose_level'].mean(), 1)} mg/dL")

    tab_dist, tab_adv, tab_tbl = st.tabs(
        ["Distribusi & Korelasi", "Scatter Animasi, Sunburst & Sankey", "Tabel Data Interaktif"]
    )

    with tab_dist:
        # Baris 1: Donut Target + Histogram Usia
        col_a, col_b = st.columns([1, 1.4])
        with col_a:
            with st.container(border=True):
                st.markdown(card_heading("Distribusi Target (stroke)", "pie-chart", accent="#0284C7"), unsafe_allow_html=True)
                counts = df["stroke_label"].value_counts()
                fig_donut = go.Figure(
                    data=[
                        go.Pie(
                            labels=counts.index.tolist(),
                            values=counts.values.tolist(),
                            hole=0.58,
                            marker=dict(
                                colors=[
                                    COLOR_NON_STROKE if lbl == "Tidak Stroke" else COLOR_STROKE
                                    for lbl in counts.index
                                ]
                            ),
                            textinfo="label+percent",
                        )
                    ]
                )
                style_plotly_fig(fig_donut, height=320, show_legend=False)
                st.plotly_chart(fig_donut, width="stretch", key="eda_donut")
                st.caption(
                    f"Data sangat tidak seimbang ({format_id_pct(stroke_pct, 2)} positif stroke), sehingga training "
                    "membutuhkan SMOTE / pembobotan kelas dan evaluasi berbasis ROC-AUC & PR-AUC."
                )

        with col_b:
            with st.container(border=True):
                st.markdown(card_heading("Distribusi Fitur Numerik", "bar-chart", accent="#06B6D4"), unsafe_allow_html=True)
                num_choice = st.radio(
                    "Pilih Fitur Numerik",
                    options=["age", "avg_glucose_level", "bmi"],
                    format_func=lambda x: {
                        "age": "Usia (Tahun)",
                        "avg_glucose_level": "Kadar Glukosa (mg/dL)",
                        "bmi": "Indeks Massa Tubuh (BMI)",
                    }[x],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                plot_df = df.dropna(subset=[num_choice])
                fig_hist = px.histogram(
                    plot_df,
                    x=num_choice,
                    color="stroke_label",
                    barmode="overlay",
                    nbins=32,
                    opacity=0.68,
                    color_discrete_map={
                        "Tidak Stroke": COLOR_NON_STROKE,
                        "Stroke": COLOR_STROKE,
                    },
                    labels={"stroke_label": "Status"},
                )
                style_plotly_fig(fig_hist, height=280)
                st.plotly_chart(fig_hist, width="stretch", key="eda_hist")
                if num_choice == "age":
                    st.caption("Kasus stroke terkonsentrasi tajam pada kelompok usia di atas 55 tahun.")
                elif num_choice == "avg_glucose_level":
                    st.caption("Kadar glukosa tinggi (>126 mg/dL) menunjukkan proporsi kasus stroke yang lebih besar.")
                else:
                    st.caption("Sebagian besar pasien berada di rentang BMI 22–34 kg/m² (201 nilai BMI kosong diimputasi saat training).")

        # Baris 2: Violin Plot + Heatmap Tingkat Stroke (Usia x Glukosa)
        col_v, col_hg = st.columns(2)
        with col_v:
            with st.container(border=True):
                st.markdown(card_heading("Violin Plot: Sebaran Stroke vs Non-Stroke", "activity", accent="#0F9D8A"), unsafe_allow_html=True)
                v_col = st.selectbox(
                    "Fitur Violin",
                    options=["age", "avg_glucose_level", "bmi"],
                    format_func=lambda x: {"age": "Usia (Tahun)", "avg_glucose_level": "Kadar Glukosa (mg/dL)", "bmi": "BMI (kg/m²)"}[x],
                    key="eda_violin_col",
                )
                v_df = df.dropna(subset=[v_col])
                fig_vio = px.violin(
                    v_df,
                    x="stroke_label",
                    y=v_col,
                    color="stroke_label",
                    box=True,
                    points=False,
                    color_discrete_map={"Tidak Stroke": COLOR_NON_STROKE, "Stroke": COLOR_STROKE},
                    labels={"stroke_label": "Status", v_col: v_col},
                )
                style_plotly_fig(fig_vio, height=300, show_legend=False)
                st.plotly_chart(fig_vio, width="stretch", key="eda_vio")

        with col_hg:
            with st.container(border=True):
                st.markdown(card_heading("Heatmap Tingkat Stroke (Usia × Glukosa)", "layers", accent="#6366F1"), unsafe_allow_html=True)
                hm_df = df.copy()
                hm_df["age_bin"] = pd.cut(hm_df["age"], bins=[0, 30, 45, 60, 75, 100], labels=["≤30", "31-45", "46-60", "61-75", ">75"])
                hm_df["glu_bin"] = pd.cut(hm_df["avg_glucose_level"], bins=[0, 90, 125, 180, 350], labels=["≤90", "91-125", "126-180", ">180"])
                piv = hm_df.pivot_table(index="age_bin", columns="glu_bin", values="stroke", aggfunc="mean", observed=False) * 100.0
                piv = piv.fillna(0).round(1)
                fig_hg = px.imshow(
                    piv,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale=[[0.0, "#CCFBF1"], [0.5, "#38BDF8"], [1.0, "#F43F5E"]],
                    labels={"x": "Glukosa (mg/dL)", "y": "Kelompok Usia", "color": "Stroke (%)"},
                )
                style_plotly_fig(fig_hg, height=340, show_legend=False)
                st.plotly_chart(fig_hg, width="stretch", key="eda_hg")

        # Baris 3: Tingkat Stroke per Kategori + Heatmap Korelasi
        col_c, col_d = st.columns([1.25, 1])
        with col_c:
            with st.container(border=True):
                st.markdown(card_heading("Tingkat Kejadian Stroke (%) per Kategori", "bar-chart", accent="#0284C7"), unsafe_allow_html=True)
                cat_col = st.selectbox(
                    "Pilih Variabel Kategori",
                    options=list(CATEGORY_LABELS.keys()),
                    format_func=lambda k: CATEGORY_LABELS[k],
                )
                grouped = (
                    df.groupby(cat_col, dropna=False)["stroke"]
                    .agg(["count", "sum", "mean"])
                    .reset_index()
                )
                grouped["rate_pct"] = (grouped["mean"] * 100).round(2)
                grouped[cat_col] = grouped[cat_col].astype(str)
                grouped = grouped.sort_values("rate_pct", ascending=True)

                fig_bar = go.Figure(
                    data=[
                        go.Bar(
                            y=grouped[cat_col],
                            x=grouped["rate_pct"],
                            orientation="h",
                            marker_color=COLOR_INDIGO,
                            text=[f"{r:.1f}% ({int(s)}/{int(c)})" for r, s, c in zip(grouped["rate_pct"], grouped["sum"], grouped["count"])],
                            textposition="auto",
                        )
                    ]
                )
                fig_bar.update_layout(xaxis_title="Persentase Stroke (%)")
                style_plotly_fig(fig_bar, height=340, show_legend=False)
                st.plotly_chart(fig_bar, width="stretch", key="eda_bar")
                top_cat = grouped.iloc[-1]
                st.caption(
                    f"Kategori dengan tingkat stroke tertinggi pada filter ini adalah **{top_cat[cat_col]}** "
                    f"sebesar **{format_id_pct(top_cat['rate_pct'], 2)}**."
                )

        with col_d:
            with st.container(border=True):
                st.markdown(card_heading("Heatmap Korelasi Fitur Numerik & Klinis", "target", accent="#06B6D4"), unsafe_allow_html=True)
                corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
                corr_mat = df[corr_cols].corr().round(2)
                fig_heat = px.imshow(
                    corr_mat,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale=[
                        [0.0, "#0F766E"],
                        [0.5, "#94A3B8"],
                        [1.0, "#F43F5E"],
                    ],
                    zmin=-0.4,
                    zmax=1.0,
                )
                style_plotly_fig(fig_heat, height=380, show_legend=False)
                st.plotly_chart(fig_heat, width="stretch", key="eda_heat")
                st.caption(
                    "Usia memiliki korelasi positif paling kuat dengan stroke, diikuti hipertensi, penyakit jantung, dan glukosa."
                )

    with tab_adv:
        # Scatter / Bubble Beranimasi (Play per kelompok usia)
        with st.container(border=True):
            st.markdown(
                card_heading("Scatter Interaktif Usia vs Glukosa (Animasi Kelompok Usia)", "sparkles", accent="#0284C7"),
                unsafe_allow_html=True,
            )
            sc_df = df.dropna(subset=["bmi"]).copy()
            # Sampling agar tetap ringan di Streamlit Cloud sambil mempertahankan seluruh kasus stroke
            if len(sc_df) > 700:
                pos_df = sc_df[sc_df["stroke"] == 1]
                neg_df = sc_df[sc_df["stroke"] == 0].sample(n=min(500, int((sc_df["stroke"] == 0).sum())), random_state=42)
                sc_df = pd.concat([pos_df, neg_df], ignore_index=True)

            sc_df["age_stage"] = pd.cut(
                sc_df["age"],
                bins=[0, 20, 40, 60, 100],
                labels=["0–20 thn", "21–40 thn", "41–60 thn", ">60 thn"],
            ).astype(str)
            sc_df = sc_df.sort_values("age")

            fig_sc = px.scatter(
                sc_df,
                x="age",
                y="avg_glucose_level",
                size="bmi",
                color="stroke_label",
                animation_frame="age_stage",
                range_x=[0, 86],
                range_y=[45, 290],
                color_discrete_map={"Tidak Stroke": COLOR_NON_STROKE, "Stroke": COLOR_STROKE},
                hover_data=["gender", "hypertension", "smoking_status"],
                labels={"age": "Usia", "avg_glucose_level": "Glukosa (mg/dL)", "bmi": "BMI", "stroke_label": "Status"},
            )
            style_plotly_fig(fig_sc, height=390)
            st.plotly_chart(fig_sc, width="stretch", key="eda_sc")
            st.caption("Klik tombol Play di kiri bawah grafik untuk menganimasikan sebaran pasien per kelompok usia (sampel representatif).")

        c_sun, c_san = st.columns(2)
        with c_sun:
            with st.container(border=True):
                st.markdown(card_heading("Sunburst: Pekerjaan → Status Merokok", "pie-chart", accent="#06B6D4"), unsafe_allow_html=True)
                sb_df = df.groupby(["work_type", "smoking_status"], as_index=False).agg(
                    count=("stroke", "count"),
                    rate=("stroke", "mean"),
                )
                sb_df["rate_pct"] = (sb_df["rate"] * 100).round(2)
                fig_sun = px.sunburst(
                    sb_df,
                    path=["work_type", "smoking_status"],
                    values="count",
                    color="rate_pct",
                    color_continuous_scale=[[0.0, "#14B8A6"], [0.5, "#F59E0B"], [1.0, "#F43F5E"]],
                    labels={"rate_pct": "Stroke (%)"},
                )
                style_plotly_fig(fig_sun, height=360, show_legend=False)
                st.plotly_chart(fig_sun, width="stretch", key="eda_sun")

        with c_san:
            with st.container(border=True):
                st.markdown(card_heading("Diagram Sankey: Alur Faktor → Stroke", "git-branch", accent="#6366F1"), unsafe_allow_html=True)
                # Bangun node: 0=Hipertensi, 1=Penyakit Jantung, 2=Perokok, 3=Tanpa Faktor Mayor -> 4=Stroke, 5=Tidak Stroke
                labels_sk = ["Hipertensi", "Penyakit Jantung", "Perokok Aktif", "Tanpa Faktor Mayor", "Stroke", "Tidak Stroke"]
                s_idx, t_idx, val_sk, col_sk = [], [], [], []
                groups_cond = [
                    (0, df[df["hypertension"] == 1]),
                    (1, df[df["heart_disease"] == 1]),
                    (2, df[df["smoking_status"] == "smokes"]),
                    (3, df[(df["hypertension"] == 0) & (df["heart_disease"] == 0) & (df["smoking_status"] != "smokes")]),
                ]
                for src_i, sub in groups_cond:
                    n_pos = int((sub["stroke"] == 1).sum())
                    n_neg = int((sub["stroke"] == 0).sum())
                    if n_pos > 0:
                        s_idx.append(src_i); t_idx.append(4); val_sk.append(n_pos); col_sk.append("rgba(244,63,94,0.45)")
                    if n_neg > 0:
                        s_idx.append(src_i); t_idx.append(5); val_sk.append(n_neg); col_sk.append("rgba(20,184,166,0.30)")

                fig_san = go.Figure(
                    data=[
                        go.Sankey(
                            node=dict(
                                pad=14,
                                thickness=16,
                                label=labels_sk,
                                color=[COLOR_INDIGO, "#8B5CF6", "#F59E0B", COLOR_SKY, COLOR_STROKE, COLOR_NON_STROKE],
                            ),
                            link=dict(source=s_idx, target=t_idx, value=val_sk, color=col_sk),
                        )
                    ]
                )
                style_plotly_fig(fig_san, height=360, show_legend=False)
                st.plotly_chart(fig_san, width="stretch", key="eda_san")

    with tab_tbl:
        with st.container(border=True):
            st.markdown(card_heading("Cuplikan Data Pasien Terfilter", "table", accent="#0284C7"), unsafe_allow_html=True)
            disp_df = df[
                ["gender", "age", "hypertension", "heart_disease", "work_type", "avg_glucose_level", "bmi", "smoking_status", "stroke_label"]
            ].head(200)
            st.dataframe(
                disp_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "age": st.column_config.ProgressColumn("Usia", min_value=0, max_value=85, format="%.0f thn"),
                    "avg_glucose_level": st.column_config.ProgressColumn("Glukosa", min_value=50, max_value=280, format="%.1f mg/dL"),
                    "bmi": st.column_config.NumberColumn("BMI", format="%.1f"),
                    "stroke_label": st.column_config.TextColumn("Status"),
                },
            )
            st.caption(f"Menampilkan hingga 200 dari {format_id_int(len(df))} baris pasien terfilter.")

    render_footer()
