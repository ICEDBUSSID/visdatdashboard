"""Halaman Asisten — Tampilan layar penuh StrokeSight Assistant."""

from __future__ import annotations

import streamlit as st

from views.ui_components import render_chat_panel, render_footer, render_page_header, render_topbar


def render() -> None:
    render_topbar()
    render_page_header(
        "Tanya Sight",
        "Asisten AI",
        "Tanyakan hasil prediksi, simulasi what-if, pengisian formulir, data EDA, maupun edukasi stroke.",
        icon="message",
        accent="#EC4899",
    )

    with st.container(border=True):
        render_chat_panel(mode="full")

    render_footer()
