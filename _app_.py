"""
_app_.py — Interface Streamlit para o Chatbot Orçamentário (despesa_2025.csv).

Correções v2:
  - Input legível (cor do texto branca/preta conforme tema)
  - Desambiguação com botões clicáveis funcionais
  - Propagação completa de spec (entity_col, metric, year, month)
  - Tabelas para listagens e topN
  - Formatação monetária em tabelas
"""

import html as html_mod
import json
import math
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from _etl_ import carregar_dados
from _chatbot_ import (
    perguntar,
    salvar_exemplo,
    carregar_exemplos,
    carregar_golden_dataset,
    format_money_br,
    format_pct,
)

load_dotenv()

st.set_page_config(
    page_title="Chatbot Orçamentário — Portal da Transparência de Roraima",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS — CORRIGIDO: input legível em temas claro e escuro
# ============================================================
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .stApp { background: linear-gradient(180deg, #F8FBFF 0%, #FFFFFF 100%); }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2C3E50 0%, #31465B 100%) !important;
        border-right: none !important;
    }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    .sidebar-title {
        font-size: 1.42rem; font-weight: 800; text-align: center;
        line-height: 1.35; padding: 1.4rem 0 0.8rem 0;
        border-bottom: 2px solid rgba(255,255,255,0.15); margin-bottom: 1.8rem;
    }
    .upload-section {
        background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.05);
        border-radius: 16px; padding: 1rem; margin-bottom: 1.4rem;
    }
    .upload-label {
        font-size: 0.86rem; font-weight: 700; margin-bottom: 0.85rem;
        text-transform: uppercase; letter-spacing: 1px;
    }
    .upload-file-name {
        background: rgba(255,255,255,0.14); border-radius: 10px;
        padding: 0.6rem 0.7rem; text-align: center;
        font-size: 0.9rem; font-family: monospace; word-break: break-word; margin-top: 0.65rem;
    }
    .metadata {
        margin-top: 1.4rem; padding: 1rem;
        background: rgba(0,0,0,0.16); border-radius: 14px;
    }
    .metadata p { font-size: 0.82rem; margin: 0.32rem 0; opacity: 0.95; }
    .stSidebar .stButton > button {
        background: rgba(255,255,255,0.12) !important;
        border: 1px solid rgba(255,255,255,0.16) !important;
        border-radius: 10px !important; color: #FFFFFF !important;
        width: 100%; font-weight: 600 !important; min-height: 42px !important;
    }
    .stSidebar .stButton > button:hover {
        background: rgba(255,255,255,0.22) !important;
    }

    /* Main */
    .main .block-container {
        padding-top: 1rem !important; padding-bottom: 9rem !important; max-width: 1420px;
    }
    .main-header-sticky {
        position: sticky; top: 0.25rem; z-index: 40;
        margin-bottom: 1.2rem; backdrop-filter: blur(10px);
    }
    .main-header-card {
        background: rgba(255,255,255,0.86); border: 1px solid rgba(226,232,240,0.85);
        box-shadow: 0 8px 28px rgba(15,23,42,0.06); border-radius: 20px; padding: 1rem 1.25rem;
    }
    .main-header-card h1 {
        margin: 0; font-size: 1.72rem; font-weight: 800; color: #1E2F44; text-align: center;
    }
    .main-header-card p {
        margin: 0.35rem 0 0 0; font-size: 0.97rem; color: #6B7A90; text-align: center;
    }

    /* Bolhas */
    .user-bubble-wrap {
        display: flex; justify-content: flex-end; width: 100%; margin: 0.15rem 0 0.95rem 0;
    }
    .user-bubble {
        background: linear-gradient(180deg, #F0F5FA 0%, #EAF0F6 100%);
        color: #1F3145; border: 1px solid #E4EBF3;
        border-radius: 18px 18px 8px 18px; padding: 0.95rem 1.1rem; max-width: 72%;
        box-shadow: 0 4px 14px rgba(15,23,42,0.04);
        font-weight: 700; line-height: 1.52; word-break: break-word;
    }
    .assistant-bubble-wrap {
        display: flex; justify-content: flex-start; width: 100%; margin: 0.15rem 0 0.85rem 0;
    }
    .assistant-bubble {
        background: linear-gradient(180deg, #EAF5FF 0%, #E3F1FF 100%);
        color: #17354D; border: 1px solid #D8EAFB;
        border-radius: 18px 18px 18px 8px; padding: 0.95rem 1.1rem; max-width: 76%;
        box-shadow: 0 6px 18px rgba(59,130,246,0.08);
        line-height: 1.55; word-break: break-word;
    }

    /* Cards */
    .big-total-card {
        background: linear-gradient(135deg, #F8FBFF 0%, #EEF6FF 100%);
        border: 1px solid #DDEBFB; border-radius: 20px; padding: 1.1rem 1.2rem;
        box-shadow: 0 10px 28px rgba(59,130,246,0.08); margin-bottom: 0.75rem;
    }
    .big-total-label { font-size: 0.95rem; font-weight: 700; color: #55708A; margin-bottom: 0.35rem; }
    .big-total-value {
        font-size: clamp(2rem, 3vw, 3.1rem); line-height: 1.08; font-weight: 900; color: #203247;
        word-break: break-word; overflow-wrap: anywhere;
    }
    .summary-card {
        background: rgba(255,255,255,0.96); border: 1px solid #E6EDF5;
        border-radius: 18px; padding: 1rem;
        box-shadow: 0 8px 24px rgba(15,23,42,0.04); min-height: 118px;
    }
    .summary-label { font-size: 0.92rem; font-weight: 700; color: #5F738A; margin-bottom: 0.4rem; }
    .summary-value {
        font-size: clamp(2rem, 2.6vw, 3rem); line-height: 1.04; font-weight: 900; color: #2A3242;
        word-break: break-word; overflow-wrap: anywhere;
    }

    /* Chips */
    .chips-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.15rem 0 0.85rem 0; }
    .chip {
        background: #F1F7FE; color: #2E567A; border: 1px solid #D5E7FA;
        border-radius: 999px; padding: 0.42rem 0.78rem;
        font-size: 0.86rem; font-weight: 700; line-height: 1.2;
    }

    /* Tabela */
    .table-shell {
        background: rgba(255,255,255,0.94); border: 1px solid #E4ECF4;
        border-radius: 18px; box-shadow: 0 10px 28px rgba(15,23,42,0.05);
        padding: 0.9rem; margin: 0.15rem 0 0.95rem 0;
    }
    .table-shell-header {
        display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem;
    }
    .table-shell-title { font-size: 0.96rem; font-weight: 800; color: #334B63; }
    .table-shell-subtitle { font-size: 0.82rem; color: #7A8EA5; }

    /* Desambiguação */
    .disamb-hero {
        background: linear-gradient(180deg, #FFF9EC 0%, #FFF5DA 100%);
        color: #654B12; border: 1px solid #F2D483; border-radius: 18px;
        padding: 1rem 1rem 0.85rem 1rem;
        box-shadow: 0 10px 24px rgba(245,158,11,0.08); margin-bottom: 0.85rem;
    }
    .disamb-title { font-size: 1rem; font-weight: 800; margin-bottom: 0.2rem; }
    .disamb-subtitle { font-size: 0.92rem; color: #816421; }
    .disamb-helper { font-size: 0.85rem; color: #8F7430; margin-top: 0.45rem; }

    /* INPUT FIX: visível em temas claro E escuro */
    [data-testid="stChatInput"] { margin-top: 1rem !important; }
    [data-testid="stChatInput"] > div {
        background: #FFFFFF !important;
        border-radius: 999px !important;
        border: 2px solid #3B82F6 !important;
        box-shadow: 0 10px 30px rgba(37,99,235,0.10) !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input {
        color: #1E293B !important;
        background: #FFFFFF !important;
        -webkit-text-fill-color: #1E293B !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        caret-color: #1E293B !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] input::placeholder {
        color: #8AA0B6 !important;
        -webkit-text-fill-color: #8AA0B6 !important;
        font-weight: 500 !important;
    }
    /* Também forçar no bottom-container se existir */
    [data-testid="stBottom"] [data-testid="stChatInput"] textarea,
    [data-testid="stBottom"] [data-testid="stChatInput"] input {
        color: #1E293B !important;
        background: #FFFFFF !important;
        -webkit-text-fill-color: #1E293B !important;
    }

    .message-meta { color: #7D8C9C; font-size: 0.84rem; margin-top: 0.15rem; margin-bottom: 0.75rem; }

    @media (max-width: 1100px) {
        .user-bubble, .assistant-bubble { max-width: 92%; }
    }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# Helpers
# ============================================================
MONEY_COL_KEYWORDS = {"pago", "liquidado", "empenhado", "valor", "total"}
_SLOT_LABELS = {
    "razaoSocialCredor": "Credor",
    "dsNaturezaDespesa": "Natureza de Despesa",
    "descUnidadeOrcamentaria": "Unidade Orçamentária",
    "descricaoFuncao": "Função",
    "paoe": "Programa/Ação",
    "fonteRecurso": "Fonte de Recurso",
}


def _esc(text: Any) -> str:
    return html_mod.escape("" if text is None else str(text)).replace("\n", "<br>")


def _safe_money(value: Any) -> str:
    if value is None:
        return "R$ 0,00"
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("R$"):
            return s
        try:
            return format_money_br(float(s.replace(".", "").replace(",", ".")))
        except Exception:
            return s
    try:
        if pd.isna(value):
            return "R$ 0,00"
    except Exception:
        pass
    try:
        return format_money_br(float(value))
    except Exception:
        return str(value)


def _is_money_col(col_name: str) -> bool:
    cl = col_name.strip().lower()
    return any(kw in cl for kw in MONEY_COL_KEYWORDS)


def _extract_filters(filters_data: Any) -> List[str]:
    if not filters_data:
        return []
    if isinstance(filters_data, list):
        return [str(x) for x in filters_data if str(x).strip()]
    if isinstance(filters_data, dict):
        if isinstance(filters_data.get("filters"), list):
            return [str(x) for x in filters_data["filters"] if str(x).strip()]
        return [f"{k}: {v}" for k, v in filters_data.items() if v not in (None, "", [], {})]
    return [str(filters_data)]


def _render_chips(filters_data: Any) -> None:
    items = _extract_filters(filters_data)
    if not items:
        return
    chips = "".join(f'<span class="chip">🔎 {_esc(item)}</span>' for item in items)
    st.markdown(f'<div class="chips-row">{chips}</div>', unsafe_allow_html=True)


def _format_table(table_ui: Dict[str, Any]) -> Optional[pd.DataFrame]:
    if not table_ui or not isinstance(table_ui, dict):
        return None
    columns = table_ui.get("columns", [])
    rows = table_ui.get("rows", [])
    if not rows:
        return None
    try:
        if isinstance(rows[0], dict):
            df_t = pd.DataFrame(rows)
            if columns:
                ordered = [c for c in columns if c in df_t.columns]
                others = [c for c in df_t.columns if c not in ordered]
                df_t = df_t[ordered + others]
        else:
            df_t = pd.DataFrame(rows, columns=columns if columns else None)
    except Exception:
        return None
    if df_t.empty:
        return None
    for col in df_t.columns:
        if _is_money_col(col):
            df_t[col] = df_t[col].apply(_safe_money)
    return df_t


def _table_height(df_t: Optional[pd.DataFrame]) -> int:
    if df_t is None or df_t.empty:
        return 180
    n = len(df_t)
    if n <= 3: return 140
    if n <= 5: return 200
    if n <= 10: return 320
    return 420


def _render_table(df_t: Optional[pd.DataFrame], title: str = "Resultados") -> None:
    if df_t is None or df_t.empty:
        return
    st.markdown(
        f'<div class="table-shell"><div class="table-shell-header">'
        f'<div class="table-shell-title">{_esc(title)}</div>'
        f'<div class="table-shell-subtitle">{len(df_t)} registro(s)</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    try:
        st.dataframe(df_t, use_container_width=True, hide_index=True, height=_table_height(df_t))
    except TypeError:
        st.dataframe(df_t, use_container_width=True, height=_table_height(df_t))


def _render_big_total(label: str, value: Any) -> None:
    if isinstance(value, (int, float)):
        display = _safe_money(value)
    else:
        display = _esc(str(value))
    st.markdown(
        f'<div class="big-total-card">'
        f'<div class="big-total-label">{_esc(label or "Valor")}</div>'
        f'<div class="big-total-value">{display}</div></div>',
        unsafe_allow_html=True,
    )


def _render_summary_card(label: str, value: Any) -> None:
    st.markdown(
        f'<div class="summary-card">'
        f'<div class="summary-label">{_esc(str(label))}</div>'
        f'<div class="summary-value">{_esc(str(value))}</div></div>',
        unsafe_allow_html=True,
    )


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return (text or "").strip()


# ============================================================
# Normalizar resultado
# ============================================================
def _normalize_chatbot_result(result: Any, elapsed: float) -> Dict[str, Any]:
    if isinstance(result, tuple) and len(result) == 2:
        answer, artefato = result
        details = None
        ui = None
        pending = None
        if isinstance(artefato, str):
            try:
                payload = json.loads(artefato)
                if isinstance(payload, dict):
                    details = payload.get("evidence")
                    ui = payload.get("ui")
                    pending = payload.get("pending")
            except Exception:
                pass
        # Strip timer from answer
        answer = re.sub(r"\n*⏱️.*$", "", answer).strip()
        return {"role": "assistant", "content": answer, "ui": ui,
                "details": details, "pending": pending, "elapsed": elapsed}
    return {"role": "assistant", "content": str(result), "ui": None,
            "details": None, "pending": None, "elapsed": elapsed}


# ============================================================
# Renderização de mensagens
# ============================================================
def _render_user_bubble(text: str) -> None:
    st.markdown(
        f'<div class="user-bubble-wrap"><div class="user-bubble">{_esc(text)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_assistant_msg(msg: Dict[str, Any], msg_idx: int, pending_idx: Optional[int]) -> None:
    ui = msg.get("ui")
    content = msg.get("content", "") or ""
    elapsed = msg.get("elapsed")
    details = msg.get("details")

    if not isinstance(ui, dict):
        st.markdown(
            f'<div class="assistant-bubble-wrap"><div class="assistant-bubble">{_esc(content)}</div></div>',
            unsafe_allow_html=True,
        )
        if elapsed:
            st.markdown(f'<div class="message-meta">⏱️ {elapsed:.2f}s</div>', unsafe_allow_html=True)
        if st.session_state.mostrar_debug and details:
            with st.expander("📋 Detalhes"):
                st.json(details)
        return

    kind = ui.get("kind")
    summary = ui.get("summary") or {}
    filters_data = ui.get("filters")
    table_ui = ui.get("table")
    pending_ui = ui.get("pending") or msg.get("pending") or {}
    is_interactive = (kind == "disambiguation" and msg_idx == pending_idx and isinstance(msg.get("pending"), dict))
    headline = _first_line(content)

    # ── TOTAL ──
    if kind == "total":
        if headline:
            st.markdown(
                f'<div class="assistant-bubble-wrap"><div class="assistant-bubble">{_esc(headline)}</div></div>',
                unsafe_allow_html=True,
            )
        _render_big_total(summary.get("metric_label", "Valor"), summary.get("metric_value", 0))
        _render_chips(filters_data)
        if elapsed:
            st.markdown(f'<div class="message-meta">⏱️ {elapsed:.2f}s</div>', unsafe_allow_html=True)
        if st.session_state.mostrar_debug and details:
            with st.expander("📋 Detalhes"):
                st.json(details)
        return

    # ── LISTING ──
    if kind == "listing":
        if headline:
            st.markdown(
                f'<div class="assistant-bubble-wrap"><div class="assistant-bubble">{_esc(headline)}</div></div>',
                unsafe_allow_html=True,
            )
        count_shown = summary.get("count_shown", 0)
        count_total = summary.get("count_total", count_shown)
        grain = str(summary.get("grain", "item"))
        metric_label = str(summary.get("metric_label", "valor"))

        grain_label = _SLOT_LABELS.get(grain, grain)

        c1, c2, c3 = st.columns(3)
        with c1:
            _render_summary_card("Itens exibidos", count_shown)
        with c2:
            _render_summary_card("Total encontrado", count_total)
        with c3:
            _render_summary_card("Métrica", metric_label.capitalize())

        _render_chips(filters_data)
        df_table = _format_table(table_ui)
        if df_table is not None:
            _render_table(df_table, title=f"Resultado por {grain_label}")
        if elapsed:
            st.markdown(f'<div class="message-meta">⏱️ {elapsed:.2f}s</div>', unsafe_allow_html=True)
        if st.session_state.mostrar_debug and details:
            with st.expander("📋 Detalhes"):
                st.json(details)
        return

    # ── DISAMBIGUATION ──
    if kind == "disambiguation":
        options: List[str] = []
        slot = None
        if isinstance(pending_ui, dict):
            slot = pending_ui.get("slot")
            options = pending_ui.get("options", []) or []
        elif isinstance(msg.get("pending"), dict):
            slot = msg["pending"].get("slot")
            options = msg["pending"].get("options", []) or []

        slot_label = _SLOT_LABELS.get(slot, slot) if slot else "item"

        st.markdown(
            f'<div class="disamb-hero">'
            f'<div class="disamb-title">Encontrei mais de uma opção possível</div>'
            f'<div class="disamb-subtitle">Escolha o(a) {_esc(slot_label.lower())} correto(a).</div>'
            f'<div class="disamb-helper">Clique em uma opção abaixo.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not options:
            st.warning("Nenhuma opção disponível.")
        elif is_interactive:
            max_label = max(len(str(o)) for o in options) if options else 0
            cols_count = 2 if len(options) <= 6 and max_label <= 50 else 1
            rows_count = math.ceil(len(options) / cols_count)
            idx = 0
            for _ in range(rows_count):
                cols = st.columns(cols_count)
                for col in cols:
                    if idx >= len(options):
                        break
                    opt_label = str(options[idx])
                    opt_number = idx + 1
                    with col:
                        if st.button(f"{opt_number}. {opt_label}",
                                     key=f"disamb_{msg_idx}_{opt_number}",
                                     use_container_width=True):
                            st.session_state.disambiguation_choice = {
                                "msg_idx": msg_idx,
                                "option_idx": idx,
                                "option_value": opt_label,
                            }
                    idx += 1
        else:
            st.caption("Desambiguação já respondida.")
            for i, opt in enumerate(options):
                st.markdown(f"- **{i+1}.** {opt}")

        if elapsed:
            st.markdown(f'<div class="message-meta">⏱️ {elapsed:.2f}s</div>', unsafe_allow_html=True)
        if st.session_state.mostrar_debug and details:
            with st.expander("📋 Detalhes"):
                st.json(details)
        return

    # ── FALLBACK ──
    st.markdown(
        f'<div class="assistant-bubble-wrap"><div class="assistant-bubble">{_esc(content)}</div></div>',
        unsafe_allow_html=True,
    )
    if elapsed:
        st.markdown(f'<div class="message-meta">⏱️ {elapsed:.2f}s</div>', unsafe_allow_html=True)
    if st.session_state.mostrar_debug and details:
        with st.expander("📋 Detalhes"):
            st.json(details)


# ============================================================
# Cache
# ============================================================
@st.cache_data(show_spinner=False)
def _load_df(path: str):
    try:
        return carregar_dados(path)
    except FileNotFoundError:
        st.error(f"Arquivo não encontrado: `{path}`")
        st.stop()
    except Exception as e:
        st.error(f"Erro ao carregar dados: {e}")
        st.stop()


@st.cache_data(show_spinner=False)
def _load_examples():
    out = []
    if callable(carregar_exemplos):
        out += carregar_exemplos() or []
    if callable(carregar_golden_dataset):
        out += carregar_golden_dataset() or []
    return out


# ============================================================
# Session State
# ============================================================
DEFAULTS = {
    "historico": [],
    "resposta_cache": {},
    "pergunta_rapida": None,
    "usar_fallback": True,
    "mostrar_debug": False,
    "disambiguation_choice": None,
}
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-title">📊 Chatbot<br>Orçamentário Portal da Transparência Roraima</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="upload-section"><div class="upload-label">📁 Dados</div></div>',
        unsafe_allow_html=True,
    )
    caminho_csv = st.text_input("Caminho do CSV", value="data/despesa_2025.csv", label_visibility="collapsed")
    st.markdown(
        f'<div class="upload-file-name">{_esc(caminho_csv.split("/")[-1])}</div>',
        unsafe_allow_html=True,
    )
    df = _load_df(caminho_csv)
    total_registros = len(df)
    anos = df.attrs.get("anos_disponiveis", [])
    anos_str = ", ".join(str(a) for a in anos[:5]) if anos else "N/D"
    st.markdown(
        f'<div class="metadata">'
        f'<p>📊 <strong>Dataset:</strong> {total_registros:,} registros</p>'
        f'<p>📅 <strong>Anos:</strong> {_esc(anos_str)}</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Recarregar", use_container_width=True):
            _load_df.clear()
            st.session_state.resposta_cache = {}
            st.session_state.historico = []
            st.session_state.disambiguation_choice = None
            st.rerun()
    with col2:
        if st.button("🗑️ Limpar chat", use_container_width=True):
            st.session_state.historico = []
            st.session_state.resposta_cache = {}
            st.session_state.disambiguation_choice = None
            st.rerun()
    st.markdown("---")
    st.markdown("### ⚙️ Opções")
    st.session_state.mostrar_debug = st.toggle("🔍 Mostrar detalhes", value=st.session_state.mostrar_debug)
    st.session_state.usar_fallback = st.toggle("🧠 Usar LLM fallback", value=st.session_state.usar_fallback)
    st.markdown("---")
    exemplos = _load_examples()
    st.info(f"📄 {len(exemplos)} exemplos na base")
    st.markdown("---")
    st.markdown("### 💡 Exemplos")
    exemplos_rapidos = [
        "Quanto foi pago em 2025?",
        "Qual o total liquidado em 2025?",
        "Quanto foi pago para CAERR em 2025?",
        "Quanto foi pago para Roraima Energia?",
        "Qual o total pago em diárias em 2025?",
        "Qual o total gasto pela SEINF em 2025?",
        "Liste os 5 maiores credores de 2025",
        "Diferença entre empenhado e liquidado em 2025",
        "Top 3 unidades orçamentárias por total pago",
    ]
    for ex in exemplos_rapidos:
        if st.button(ex, use_container_width=True):
            st.session_state.pergunta_rapida = ex


# ============================================================
# Processar desambiguação
# ============================================================
if st.session_state.disambiguation_choice is not None:
    choice = st.session_state.disambiguation_choice
    st.session_state.disambiguation_choice = None

    msg_idx = choice["msg_idx"]
    option_value = choice["option_value"]

    if msg_idx < len(st.session_state.historico):
        msg = st.session_state.historico[msg_idx]
        pending = msg.get("pending") or {}
        msg["pending"] = False  # Marcar como resolvida

        st.session_state.historico.append({"role": "user", "content": option_value})

        original_spec = pending.get("spec", {})
        original_question = pending.get("question", "")
        entity_col = pending.get("slot", original_spec.get("entity_col"))

        spec_override = {
            **original_spec,
            "entity_col": entity_col,
            "entity_text": option_value,
            "force_exact_match": True,
        }

        with st.spinner("🚀 Processando..."):
            t0 = time.time()
            raw = perguntar(original_question, df, exemplos=exemplos,
                            retornar_codigo=True, usar_agente_fallback=st.session_state.usar_fallback,
                            spec_override=spec_override)
            elapsed = time.time() - t0

        nova_msg = _normalize_chatbot_result(raw, elapsed)
        st.session_state.historico.append(nova_msg)
        st.rerun()


# ============================================================
# Header
# ============================================================
st.markdown(
    '<div class="main-header-sticky"><div class="main-header-card">'
    '<h1>💬 Chat — Consulta Orçamentária</h1>'
    '<p>Pergunte sobre gastos públicos, credores, empenhos e liquidações</p>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ============================================================
# Renderizar histórico
# ============================================================
pending_idx = None
for i, msg in enumerate(st.session_state.historico):
    if msg.get("role") == "assistant" and isinstance(msg.get("pending"), dict) and pending_idx is None:
        pending_idx = i

for i, msg in enumerate(st.session_state.historico):
    if msg.get("role") == "user":
        _render_user_bubble(msg.get("content", ""))
    else:
        _render_assistant_msg(msg, i, pending_idx)

# ============================================================
# Input
# ============================================================
pergunta_input = st.chat_input("Digite sua consulta sobre dados orçamentários...")

if st.session_state.pergunta_rapida:
    pergunta_input = st.session_state.pergunta_rapida
    st.session_state.pergunta_rapida = None

if pergunta_input:
    txt = pergunta_input.strip()
    if txt:
        st.session_state.historico.append({"role": "user", "content": txt})

        cache_key = (txt, st.session_state.usar_fallback, caminho_csv)
        cached = st.session_state.resposta_cache.get(cache_key)
        if cached:
            st.session_state.historico.append(cached)
            st.rerun()

        with st.spinner("🚀 Consultando dados..."):
            t0 = time.time()
            raw = perguntar(txt, df, exemplos=exemplos, retornar_codigo=True,
                            usar_agente_fallback=st.session_state.usar_fallback)
            elapsed = time.time() - t0

        nova_msg = _normalize_chatbot_result(raw, elapsed)
        st.session_state.historico.append(nova_msg)
        if not nova_msg.get("pending"):
            st.session_state.resposta_cache[cache_key] = nova_msg
        st.rerun()
