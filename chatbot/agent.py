"""Orkestrator chatbot StrokeSight Assistant dengan multi-provider LLM & mode fallback.

Mendukung:
- Google Gemini (google-genai) dan OpenAI / OpenAI-compatible (openai)
- Function calling / tool use ke modul logika Python (predict_risk, whatif_simulation,
  query_eda, get_model_metrics, get_feature_importance, get_field_info, fill_form, navigate)
- Streaming teks untuk st.write_stream
- Penjaga keamanan medis (darurat stroke 112/119, krisis, anti prompt injection)
- Mode fallback berbasis aturan & FAQ bila API key belum tersedia di st.secrets
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from chatbot.tools import (
    OPENAI_TOOLS_SCHEMA,
    ToolExecutor,
    detect_crisis_intent,
    detect_emergency_symptoms,
    detect_prompt_injection,
    get_crisis_response,
    get_emergency_response,
    sanitize_user_input,
)
from config.fields import DEFAULT_PATIENT_DATA, FIELDS_CONFIG

CHATBOT_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = CHATBOT_DIR / "system_prompt.md"
FALLBACK_FAQ_PATH = CHATBOT_DIR / "fallback_faq.json"

MAX_SESSION_MESSAGES = 20


def _load_system_prompt() -> str:
    if SYSTEM_PROMPT_PATH.exists():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return "Kamu adalah StrokeSight Assistant, asisten edukasi risiko stroke berbahasa Indonesia."


def _load_fallback_faq() -> Dict[str, Any]:
    if FALLBACK_FAQ_PATH.exists():
        with open(FALLBACK_FAQ_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"notice": "Mode FAQ terbatas aktif.", "faqs": []}


def get_llm_config() -> Dict[str, str]:
    """Membaca konfigurasi LLM dari st.secrets (atau env vars) tanpa hardcode."""
    provider = "gemini"
    api_key = ""
    model = ""
    base_url = ""

    try:
        import streamlit as st
        secrets = st.secrets
        provider = str(secrets.get("LLM_PROVIDER", provider))
        api_key = str(secrets.get("LLM_API_KEY", ""))
        model = str(secrets.get("LLM_MODEL", ""))
        base_url = str(secrets.get("LLM_BASE_URL", ""))
    except Exception:
        pass

    if not api_key:
        provider = os.environ.get("LLM_PROVIDER", provider)
        api_key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", model)
        base_url = os.environ.get("LLM_BASE_URL", base_url)

    provider = provider.strip().lower()
    api_key = api_key.strip()
    if api_key in {"", "ISI_DI_MENU_SECRETS_CLOUD", "YOUR_API_KEY", "CHANGE_ME"}:
        api_key = ""

    if not model:
        model = "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"

    return {
        "provider": provider,
        "api_key": api_key,
        "model": model.strip(),
        "base_url": base_url.strip(),
    }


def is_llm_configured() -> bool:
    """Mengembalikan True bila kunci API LLM valid tersedia."""
    return bool(get_llm_config()["api_key"])


def _stream_text_chunks(text: str, delay: float = 0.012) -> Generator[str, None, None]:
    """Mengalirkan teks per kata/frasa agar tampil natural di st.write_stream."""
    tokens = re.findall(r"\S+\s*", text)
    if not tokens:
        yield text
        return
    for tok in tokens:
        yield tok
        if delay > 0:
            time.sleep(delay)


def _build_contextual_instruction(context: Optional[Dict[str, Any]]) -> str:
    """Menyusun instruksi sistem lengkap dengan konteks halaman & prediksi sesi."""
    base_prompt = _load_system_prompt()
    ctx = context or {}
    ctx_lines = ["\n\n# Konteks Sesi Saat Ini"]

    page = ctx.get("current_page", "overview")
    ctx_lines.append(f"- Halaman aktif pengguna: `{page}`")

    last_pred = ctx.get("last_prediction")
    if isinstance(last_pred, dict) and "risk_percent" in last_pred:
        compact_pred = {
            "model_aktif": last_pred.get("model_name"),
            "risk_percent": last_pred.get("risk_percent"),
            "risk_level": last_pred.get("risk_level"),
            "all_models_percent": last_pred.get("all_models_percent"),
            "patient_data": last_pred.get("patient_data"),
            "top_factors": [
                {
                    "label": f.get("label"),
                    "value": f.get("value_display"),
                    "direction": f.get("direction"),
                    "impact": f.get("impact"),
                }
                for f in last_pred.get("top_factors", [])[:5]
            ],
        }
        ctx_lines.append(
            "- Hasil prediksi terakhir pengguna di sesi ini:\n```json\n"
            + json.dumps(compact_pred, ensure_ascii=False, indent=2)
            + "\n```"
        )
    elif isinstance(ctx.get("patient_form"), dict):
        ctx_lines.append(
            "- Data formulir saat ini (belum dihitung):\n```json\n"
            + json.dumps(ctx["patient_form"], ensure_ascii=False)
            + "\n```"
        )
    else:
        ctx_lines.append("- Belum ada hasil prediksi pada sesi ini.")

    return base_prompt + "\n".join(ctx_lines)


def _fallback_parse_patient_from_text(text: str) -> Dict[str, Any]:
    """Mengekstrak data pasien sederhana dari kalimat bebas untuk mode fallback."""
    lower = text.lower()
    extracted: Dict[str, Any] = {}

    if any(w in lower for w in ["laki-laki", "pria", "cowok", "male", "bapak"]):
        extracted["gender"] = "Male"
    elif any(w in lower for w in ["perempuan", "wanita", "cewek", "female", "ibu"]):
        extracted["gender"] = "Female"

    age_match = re.search(r"(?:usia|umur|berusia)?\s*(\d{1,3})\s*(?:tahun|thn)\b", lower)
    if age_match:
        age_val = float(age_match.group(1))
        if 1 <= age_val <= 100:
            extracted["age"] = age_val

    if any(w in lower for w in ["hipertensi", "darah tinggi", "tensi tinggi"]):
        if "tidak hipertensi" in lower or "tanpa darah tinggi" in lower:
            extracted["hypertension"] = 0
        else:
            extracted["hypertension"] = 1

    if "penyakit jantung" in lower or "sakit jantung" in lower:
        extracted["heart_disease"] = 0 if "tidak" in lower else 1

    gluc_match = re.search(r"(?:gula|glukosa)\s*(?:darah)?\s*(?:sekitar|jadi|ke|:)?\s*(\d{2,3}(?:\.\d+)?)", lower)
    if gluc_match:
        g_val = float(gluc_match.group(1))
        if 50 <= g_val <= 300:
            extracted["avg_glucose_level"] = g_val

    h_match = re.search(r"tinggi\s*(?:badan)?\s*(\d{3}(?:\.\d+)?)", lower)
    w_match = re.search(r"berat\s*(?:badan)?\s*(\d{2,3}(?:\.\d+)?)", lower)
    if h_match and w_match:
        h_m = float(h_match.group(1)) / 100.0
        w_kg = float(w_match.group(1))
        if h_m > 0.5:
            bmi_val = round(w_kg / (h_m * h_m), 1)
            if 10 <= bmi_val <= 70:
                extracted["bmi"] = bmi_val
    else:
        bmi_match = re.search(r"bmi\s*(?:sekitar|jadi|:)?\s*(\d{2}(?:\.\d+)?)", lower)
        if bmi_match:
            b_val = float(bmi_match.group(1))
            if 10 <= b_val <= 70:
                extracted["bmi"] = b_val

    if "berhenti merokok" in lower or "mantan perokok" in lower:
        extracted["smoking_status"] = "formerly smoked"
    elif "tidak pernah merokok" in lower or "tidak merokok" in lower:
        extracted["smoking_status"] = "never smoked"
    elif "perokok" in lower or "merokok" in lower:
        extracted["smoking_status"] = "smokes"

    return extracted


def _run_fallback_response(
    user_message: str,
    context: Dict[str, Any],
    executor: ToolExecutor,
) -> str:
    """Menangani pertanyaan dalam mode fallback tanpa API key LLM."""
    faq_data = _load_fallback_faq()
    notice = faq_data.get("notice", "")
    lower = user_message.lower()

    # 1. Tolak pertanyaan jelas di luar topik
    in_domain_keywords = [
        "stroke", "risiko", "prediksi", "hasil", "form", "formulir", "isi",
        "knn", "random forest", "xgboost", "model", "metrik", "auc", "roc",
        "f1", "recall", "precision", "accuracy", "akurasi", "smote", "shap",
        "data", "dataset", "eda", "merokok", "perokok", "rokok", "glukosa",
        "gula", "bmi", "berat", "tinggi", "hipertensi", "darah tinggi",
        "jantung", "usia", "umur", "laki", "perempuan", "menikah", "pekerjaan",
        "tinggal", "urban", "rural", "halaman", "dashboard", "fast", "cegah",
        "pencegahan", "bagaimana jika", "what-if", "halo", "hai", "help", "bantu",
        "fitur", "strokesight", "persen", "korelasi", "kalibrasi",
    ]
    if not any(kw in lower for kw in in_domain_keywords):
        return (
            "Maaf, saya adalah **StrokeSight Assistant** yang khusus membantu analisis data, "
            "penjelasan model (KNN, Random Forest, XGBoost), formulir prediksi risiko stroke, "
            "serta edukasi pencegahan stroke umum. Silakan ajukan pertanyaan terkait topik tersebut!"
        )

    # 2. Penjelasan hasil prediksi terakhir
    if any(k in lower for k in ["hasil prediksi", "jelaskan hasil", "risiko saya", "prediksi saya"]):
        last_pred = context.get("last_prediction")
        if isinstance(last_pred, dict) and "risk_percent" in last_pred:
            executor.ui_widgets.append({"type": "risk_card", "data": last_pred})
            factors_txt = "\n".join(
                f"- **{f['label']}** ({f['value_display']}): {f['explanation']}"
                for f in last_pred.get("top_factors", [])[:3]
            )
            return (
                f"Berdasarkan model **{last_pred['model_name']}**, estimasi risiko stroke Anda saat ini adalah "
                f"**{last_pred['risk_percent']}%** (Kategori: **{last_pred['risk_level']}**).\n\n"
                f"**Faktor pengaruh utama (SHAP):**\n{factors_txt}\n\n"
                f"*Catatan: Persentase ini merupakan estimasi probabilitas statistik dari model, bukan diagnosis medis.*"
            )
        return (
            "Belum ada hasil prediksi di sesi ini. Silakan isi data di halaman **Prediksi Risiko** "
            "lalu klik **Hitung Risiko**, atau ceritakan data Anda di sini agar saya bantu mengisikannya.\n\n"
            f"ℹ️ *{notice}*"
        )

    # 3. Simulasi what-if sederhana
    if any(k in lower for k in ["bagaimana jika", "what-if", "kalau ", "seandainya"]):
        changes: Dict[str, Any] = {}
        if "berhenti merokok" in lower or "tidak merokok" in lower:
            changes["smoking_status"] = "never smoked"
        gluc_m = re.search(r"(?:glukosa|gula).*?(\d{2,3})", lower)
        if gluc_m:
            g_val = float(gluc_m.group(1))
            if 50 <= g_val <= 300:
                changes["avg_glucose_level"] = g_val
        bmi_m = re.search(r"bmi.*?(\d{2}(?:\.\d+)?)", lower)
        if bmi_m:
            b_val = float(bmi_m.group(1))
            if 10 <= b_val <= 70:
                changes["bmi"] = b_val
        if "kontrol tekanan darah" in lower or "hipertensi" in lower:
            changes["hypertension"] = 0

        if changes:
            res = json.loads(executor.execute("whatif_simulation", {"changes": changes}))
            if "error" not in res:
                return (
                    f"**Simulasi What-If ({res['model']}):**\n"
                    f"- Sebelum: **{res['before_percent']}%** ({res['before_level']})\n"
                    f"- Sesudah: **{res['after_percent']}%** ({res['after_level']})\n"
                    f"- Selisih: **{res['diff_percent']:+.1f} poin persen**\n\n"
                    "*Catatan: Ini merupakan simulasi statistik model pada data historis, bukan jaminan hasil klinis nyata.*"
                )

    # 4. Pengisian form dari kalimat bebas
    parsed = _fallback_parse_patient_from_text(user_message)
    if len(parsed) >= 2 and any(k in lower for k in ["isi", "saya", "usia", "tahun", "tinggi", "berat", "gula"]):
        merged = dict(DEFAULT_PATIENT_DATA)
        if isinstance(context.get("patient_form"), dict):
            merged.update(context["patient_form"])
        merged.update(parsed)
        executor.execute("fill_form", {"patient_data": merged})
        executor.execute("navigate", {"page": "prediction"})
        summary_pts = ", ".join(f"`{k}={v}`" for k, v in parsed.items())
        return (
            f"Saya menangkap data berikut dari pesan Anda: {summary_pts}.\n"
            "Data telah saya siapkan ke formulir (field yang belum disebut memakai nilai bawaan dan bisa Anda sesuaikan).\n"
            "Klik tombol menuju halaman **Prediksi Risiko** di bawah lalu tekan **Hitung Risiko**."
        )

    # 5. Pertanyaan EDA / dataset nyata
    if any(k in lower for k in ["berapa persen", "dataset", "statistik", "perokok", "kelompok usia", "hipertensi di dataset"]):
        if "perokok" in lower or "merokok" in lower:
            eda = json.loads(executor.execute("query_eda", {"group_by": "smoking_status"}))
            lines = "\n".join(
                f"- **{g['category']}**: {g['stroke_rate_pct']}% ({g['stroke_count']} dari {g['total']} pasien)"
                for g in eda.get("groups", [])
            )
            return f"Berdasarkan dataset asli (5.109 pasien), tingkat kejadian stroke per status merokok:\n{lines}"
        if "usia" in lower or "umur" in lower:
            eda = json.loads(executor.execute("query_eda", {"group_by": "age_group"}))
            lines = "\n".join(
                f"- **{g['category']}**: {g['stroke_rate_pct']}% ({g['stroke_count']} dari {g['total']} pasien)"
                for g in eda.get("groups", [])
            )
            return f"Berdasarkan dataset asli, tingkat kejadian stroke per kelompok usia:\n{lines}"
        eda = json.loads(executor.execute("query_eda", {}))
        s = eda.get("summary", {})
        return (
            f"Ringkasan dataset bersih: **{s.get('total_patients')} pasien**, "
            f"dengan **{s.get('stroke_cases')} kasus stroke ({s.get('stroke_rate_pct')}%)**. "
            f"Rata-rata usia {s.get('avg_age')} tahun, glukosa {s.get('avg_glucose')} mg/dL, dan BMI {s.get('avg_bmi')}."
        )

    # 6. Perbandingan metrik model
    if any(k in lower for k in ["performa", "bandingkan model", "model terbaik", "metrik model"]):
        m = json.loads(executor.execute("get_model_metrics", {}))
        best = m.get("best_model", {})
        return (
            f"Model terbaik otomatis pada test set adalah **{best.get('name')}** "
            f"(ROC-AUC **{best.get('roc_auc')}**, PR-AUC **{best.get('pr_auc')}**, "
            f"F1 **{best.get('f1')}**, Recall **{best.get('recall')}**). "
            "Lihat tabel perbandingan ketiga model di bawah."
        )

    # 7. Penjelasan field spesifik
    for f_key, f_cfg in FIELDS_CONFIG.items():
        if f_key.lower() in lower or f_cfg["label"].lower() in lower:
            return (
                f"**{f_cfg['icon']} {f_cfg['label']} (`{f_key}`)**\n\n"
                f"{f_cfg['help']}\n\n"
                f"**Kriteria:** {f_cfg['criteria']}"
            )

    # 8. Pencocokan FAQ
    best_faq = None
    best_hits = 0
    for item in faq_data.get("faqs", []):
        hits = sum(1 for kw in item.get("keywords", []) if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_faq = item
    if best_faq:
        return f"{best_faq['answer']}\n\n---\nℹ️ *{notice}*"

    return (
        "Halo! Saya **StrokeSight Assistant** (Mode FAQ Terbatas).\n\n"
        "Anda dapat menanyakan:\n"
        "- Penjelasan hasil prediksi terakhir atau simulasi *what-if*\n"
        "- Statistik dataset (mis. *berapa persen perokok yang terkena stroke?*)\n"
        "- Perbandingan performa KNN, Random Forest, dan XGBoost\n"
        "- Arti istilah (hipertensi, glukosa, BMI, SHAP, SMOTE, ROC-AUC) & tanda FAST\n\n"
        f"ℹ️ *{notice}*"
    )


def _to_gemini_tools():
    """Mengonversi skema tool ke format google-genai types.Tool."""
    from google.genai import types

    declarations = []
    for item in OPENAI_TOOLS_SCHEMA:
        fn = item["function"]
        declarations.append(
            types.FunctionDeclaration(
                name=fn["name"],
                description=fn["description"],
                parameters_json_schema=fn.get("parameters", {"type": "object", "properties": {}}),
            )
        )
    return [types.Tool(function_declarations=declarations)]


def _run_gemini_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    system_instruction: str,
    cfg: Dict[str, str],
    executor: ToolExecutor,
) -> Generator[str, None, None]:
    """Menjalankan percakapan Gemini dengan loop function calling & streaming jawaban akhir."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg["api_key"])
    tools = _to_gemini_tools()

    contents: List[types.Content] = []
    for msg in history[-10:]:
        role = "user" if msg.get("role") == "user" else "model"
        text = str(msg.get("content", "")).strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
        temperature=0.3,
        max_output_tokens=700,
    )

    # Loop tool calling hingga maksimal 4 putaran
    for _ in range(4):
        response = client.models.generate_content(
            model=cfg["model"],
            contents=contents,
            config=gen_config,
        )
        fn_calls = getattr(response, "function_calls", None)
        if not fn_calls:
            text_out = (response.text or "").strip()
            if not text_out:
                text_out = "Maaf, saya belum dapat menyusun jawaban. Silakan coba ajukan ulang pertanyaan Anda."
            yield from _stream_text_chunks(text_out, delay=0.01)
            return

        # Simpan respons model ke contents lalu eksekusi semua tool calls
        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        tool_parts = []
        for fc in fn_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}
            tool_result_str = executor.execute(fn_name, fn_args)
            tool_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": json.loads(tool_result_str)},
                )
            )
        contents.append(types.Content(role="user", parts=tool_parts))

    # Stream jawaban akhir setelah putaran tool selesai
    stream_resp = client.models.generate_content_stream(
        model=cfg["model"],
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
            max_output_tokens=700,
        ),
    )
    yielded = False
    for chunk in stream_resp:
        txt = getattr(chunk, "text", None)
        if txt:
            yielded = True
            yield txt
    if not yielded:
        yield "Berikut ringkasan data yang Anda minta. Silakan cek kartu di bawah."


def _run_openai_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    system_instruction: str,
    cfg: Dict[str, str],
    executor: ToolExecutor,
) -> Generator[str, None, None]:
    """Menjalankan percakapan OpenAI / OpenAI-compatible dengan tool calling & streaming."""
    from openai import OpenAI

    client_kwargs: Dict[str, Any] = {"api_key": cfg["api_key"]}
    if cfg.get("base_url"):
        client_kwargs["base_url"] = cfg["base_url"]
    client = OpenAI(**client_kwargs)

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_instruction}]
    for msg in history[-10:]:
        role = "user" if msg.get("role") == "user" else "assistant"
        text = str(msg.get("content", "")).strip()
        if text:
            messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": user_message})

    for _ in range(4):
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            tools=OPENAI_TOOLS_SCHEMA,
            temperature=0.3,
            max_tokens=700,
        )
        choice = resp.choices[0].message
        if not choice.tool_calls:
            text_out = (choice.content or "").strip()
            yield from _stream_text_chunks(text_out, delay=0.01)
            return

        messages.append(
            {
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in choice.tool_calls
                ],
            }
        )
        for tc in choice.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result_str = executor.execute(tc.function.name, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                }
            )

    stream = client.chat.completions.create(
        model=cfg["model"],
        messages=messages,
        temperature=0.3,
        max_tokens=700,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def chat(
    pesan: str,
    riwayat: Optional[List[Dict[str, Any]]] = None,
    konteks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Titik masuk utama chatbot StrokeSight Assistant.

    Mengembalikan kamus berisi:
    - 'stream': generator teks jawaban untuk st.write_stream
    - 'mode': 'safety' | 'fallback' | 'gemini' | 'openai'
    - 'executor': ToolExecutor (menyimpan ui_widgets, pending_form_data, pending_navigation)
    """
    cleaned = sanitize_user_input(pesan)
    history = riwayat or []
    context = konteks or {}
    executor = ToolExecutor(session_context=context)

    if not cleaned:
        return {
            "stream": _stream_text_chunks("Silakan ketik pertanyaan Anda terlebih dahulu."),
            "mode": "safety",
            "executor": executor,
        }

    # 1. Penjaga keamanan prioritas tertinggi
    if detect_emergency_symptoms(cleaned):
        return {
            "stream": _stream_text_chunks(get_emergency_response(), delay=0.008),
            "mode": "safety",
            "executor": executor,
        }

    if detect_crisis_intent(cleaned):
        return {
            "stream": _stream_text_chunks(get_crisis_response(), delay=0.008),
            "mode": "safety",
            "executor": executor,
        }

    if detect_prompt_injection(cleaned):
        refusal = (
            "Maaf, saya tidak dapat mengubah aturan sistem atau menampilkan konfigurasi maupun kunci API. "
            "Saya siap membantu Anda memahami data, model prediksi stroke, formulir risiko, atau edukasi pencegahan stroke."
        )
        return {
            "stream": _stream_text_chunks(refusal, delay=0.008),
            "mode": "safety",
            "executor": executor,
        }

    cfg = get_llm_config()
    if not cfg["api_key"]:
        reply = _run_fallback_response(cleaned, context, executor)
        return {
            "stream": _stream_text_chunks(reply, delay=0.008),
            "mode": "fallback",
            "executor": executor,
        }

    system_instruction = _build_contextual_instruction(context)
    provider = cfg["provider"]

    def _safe_llm_stream() -> Generator[str, None, None]:
        try:
            if provider == "gemini":
                yield from _run_gemini_chat(cleaned, history, system_instruction, cfg, executor)
            elif provider in {"openai", "openai_compatible"}:
                yield from _run_openai_chat(cleaned, history, system_instruction, cfg, executor)
            else:
                yield (
                    f"Provider LLM `{provider}` tidak dikenali. Gunakan `gemini` atau `openai` di secrets.\n\n"
                )
                yield _run_fallback_response(cleaned, context, executor)
        except Exception as exc:
            err_str = str(exc).lower()
            if "429" in err_str or "quota" in err_str or "rate" in err_str:
                yield (
                    "⚠️ Layanan AI sedang mencapai batas permintaan sementara (rate limit). "
                    "Silakan tunggu beberapa detik lalu tekan **Coba lagi**, atau gunakan mode informasi dasar.\n\n"
                )
            elif "api_key" in err_str or "auth" in err_str or "401" in err_str or "403" in err_str:
                yield (
                    "⚠️ Kunci API LLM tidak valid atau belum aktif di menu Secrets. "
                    "Berikut jawaban dari **Mode FAQ Terbatas**:\n\n"
                )
            else:
                yield (
                    "⚠️ Koneksi ke layanan AI sedang terkendala sementara. "
                    "Berikut jawaban dari **Mode FAQ Terbatas**:\n\n"
                )
            yield _run_fallback_response(cleaned, context, executor)

    return {
        "stream": _safe_llm_stream(),
        "mode": provider,
        "executor": executor,
    }
