"""
_chatbot_.py — Motor de consulta orçamentária (versão corrigida v2).

Correções v2:
  - Credor: remove prefixos genéricos (empresa, companhia, firma, fornecedor)
  - Resolução prioriza coluna original antes de fallback global
  - Fallback global respeita ordem de prioridade das colunas
  - Token match: auto-pick quando todos os tokens da query estão no candidato
  - Aliases resolvem CAERR, Roraima Energia, etc. corretamente
  - Desambiguação preserva spec completo
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

ALLOWED_INTENTS = {"sum", "diff", "ratio", "topn_sum", "list"}
ALLOWED_METRICS = {"totalPago", "totalEmpenhado", "totalLiquidado"}

ALLOWED_ENTITY_COLS = {
    "descUnidadeOrcamentaria", "descricaoFuncao", "fonteRecurso",
    "dsNaturezaDespesa", "paoe", "razaoSocialCredor",
}
ALLOWED_GROUP_COLS = set(ALLOWED_ENTITY_COLS)

MONTH_MAP = {
    "jan": 1, "janeiro": 1, "fev": 2, "fevereiro": 2,
    "mar": 3, "marco": 3, "março": 3, "abr": 4, "abril": 4,
    "mai": 5, "maio": 5, "jun": 6, "junho": 6,
    "jul": 7, "julho": 7, "ago": 8, "agosto": 8,
    "set": 9, "setembro": 9, "out": 10, "outubro": 10,
    "nov": 11, "novembro": 11, "dez": 12, "dezembro": 12,
}

MONTH_NAMES = {
    1: "janeiro", 2: "fevereiro", 3: "março", 4: "abril",
    5: "maio", 6: "junho", 7: "julho", 8: "agosto",
    9: "setembro", 10: "outubro", 11: "novembro", 12: "dezembro",
}

FUZZY_AUTO_PICK_MIN_SCORE = float(os.getenv("CHATBOT_FUZZY_AUTO_PICK_MIN_SCORE", "0.85"))
FUZZY_AUTO_PICK_MIN_MARGIN = float(os.getenv("CHATBOT_FUZZY_AUTO_PICK_MIN_MARGIN", "0.15"))
FUZZY_MAX_OPTIONS = int(os.getenv("CHATBOT_FUZZY_MAX_OPTIONS", "20"))
FUZZY_MIN_ACCEPT_SCORE = float(os.getenv("CHATBOT_FUZZY_MIN_ACCEPT_SCORE", "0.55"))

TRAINING_DIR = os.getenv("CHATBOT_TRAINING_DIR", "training")
EXEMPLOS_PATH = os.path.join(TRAINING_DIR, "exemplos.json")
GOLDEN_JSON_PATH = os.path.join(TRAINING_DIR, "gabarito_1000.json")
GOLDEN_JSONL_PATH = os.path.join(TRAINING_DIR, "gabarito_pool_2025.jsonl")

# Prefixos genéricos a remover do texto de entidade
_GENERIC_PREFIXES = re.compile(
    r"^(?:empresa|companhia|firma|fornecedor|fornecedora|credor|credora|"
    r"orgao|órgão|secretaria|instituto|agencia|agência|fundo)\s+",
    re.IGNORECASE,
)
# Preposições e artigos residuais
_LEADING_STOPWORDS = re.compile(r"^(?:de?|da?s?|do?s?|a[os]?|à|e|para|com|em|o|os|as)\s+", re.IGNORECASE)


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm_text(s: Any) -> str:
    s = _strip_accents(str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _clean_entity_name(raw: str) -> str:
    """Remove prefixos genéricos e limpa texto de entidade."""
    t = raw.strip(" ?.;:,-")
    # Remover referências temporais da cauda
    t = re.sub(
        r"\s+(?:em|no|na|do|da|dos|das|de)\s+(?:jan(?:eiro)?|fev(?:ereiro)?|mar(?:[cç]o)?|"
        r"abr(?:il)?|mai(?:o)?|jun(?:ho)?|jul(?:ho)?|ago(?:sto)?|set(?:embro)?|"
        r"out(?:ubro)?|nov(?:embro)?|dez(?:embro)?|m[eê]s|ano|19\d{2}|20\d{2}|\d{1,2})\b.*$",
        "", t, flags=re.IGNORECASE
    ).strip(" ?.;:,-")
    # Remover prefixos genéricos
    t = _GENERIC_PREFIXES.sub("", t).strip()
    # Remover artigos/preposições iniciais
    t = _LEADING_STOPWORDS.sub("", t).strip()
    t = _LEADING_STOPWORDS.sub("", t).strip()  # duas passadas
    return t


@dataclass
class QuerySpec:
    intent: str
    metric: Optional[str] = None
    year: Optional[int] = None
    month: Optional[int] = None
    entity_col: Optional[str] = None
    entity_text: Optional[str] = None
    metric_a: Optional[str] = None
    metric_b: Optional[str] = None
    metric_num: Optional[str] = None
    metric_den: Optional[str] = None
    group_col: Optional[str] = None
    top_n: Optional[int] = None
    limit: Optional[int] = None
    force_exact_match: bool = False


# ============================================================
# Parsing
# ============================================================
def parse_year(text: str, df: pd.DataFrame) -> Optional[int]:
    m = re.search(r"\b(19\d{2}|20\d{2})\b", text)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    anos = df.attrs.get("anos_disponiveis")
    if isinstance(anos, list) and anos:
        try:
            return max(int(a) for a in anos)
        except Exception:
            pass
    return None


def parse_month(text: str) -> Optional[int]:
    for k, v in MONTH_MAP.items():
        if re.search(rf"\b{k}\b", text):
            return v
    m = re.search(r"\b(?:mes|mês)\s*(\d{1,2})\b", text)
    if m:
        mm = int(m.group(1))
        if 1 <= mm <= 12:
            return mm
    return None


def infer_metric(text_n: str) -> Optional[str]:
    if re.search(r"\bpago|pagos|pagamento|gasto|gastos|despesa\b", text_n):
        return "totalPago"
    if re.search(r"\bempenh", text_n):
        return "totalEmpenhado"
    if re.search(r"\bliquid", text_n):
        return "totalLiquidado"
    return None


def infer_intent(text_n: str) -> str:
    if re.search(r"\bdiferen[çc]a\b", text_n):
        return "diff"
    if re.search(r"\bpercentual\b|\bexecu[cç][aã]o\b", text_n):
        return "ratio"
    if re.search(r"\btop\b|\bmaiores\b|\bque mais\b|\bmenores\b", text_n):
        return "topn_sum"
    if re.search(r"\blist[ae]r?\b|\bliste\b|\bquais\b|\bmostr[ae]r?\b|\bmostre\b|\bexib[ai]r?\b|\bexiba\b", text_n):
        return "list"
    return "sum"


def infer_group_col(text_n: str) -> Optional[str]:
    if re.search(r"\bcredores?\b|\bfornecedor", text_n):
        return "razaoSocialCredor"
    if re.search(r"\bnaturezas?\b|\bdespesas?\b", text_n):
        return "dsNaturezaDespesa"
    if re.search(r"\bfun[cç][aã]o\b|\bfuncoes\b", text_n):
        return "descricaoFuncao"
    if re.search(r"\bunidade\b|\borg[aã]o\b|\bsecretaria\b", text_n):
        return "descUnidadeOrcamentaria"
    if re.search(r"\bprograma\b|\bpaoe\b|\ba[cç][aã]o\b|\bacoes\b", text_n):
        return "paoe"
    if re.search(r"\bfonte\b", text_n):
        return "fonteRecurso"
    return None


def infer_top_n(text_n: str) -> Optional[int]:
    m = re.search(r"\btop\s*(\d{1,3})\b", text_n)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,3})\s+maiores\b", text_n)
    if m:
        return int(m.group(1))
    return None


def infer_limit(text_n: str, intent: str) -> int:
    m = re.search(r"\bliste\s+(\d+)\b", text_n)
    if m:
        return min(int(m.group(1)), 500)
    m = re.search(r"\b(\d{1,3})\s+maiores\b", text_n)
    if m:
        return min(int(m.group(1)), 500)
    return 10


# ============================================================
# Extração de entidade
# ============================================================
def _extract_credor(text_n: str) -> Optional[str]:
    """Extrai nome do credor removendo prefixos genéricos."""
    patterns = [
        r"\bcredor(?:a)?\s+(.+?)(?:\s+em\s+\d|\s+no\s+|\s+na\s+|\?|$)",
        r"\bpago\s+(?:ao?|para)\s+(?:o\s+|a\s+)?(?:credor(?:a)?\s+)?(.+?)(?:\s+em\s+\d|\?|$)",
        r"\bpara\s+(?:o\s+|a\s+)?(?:credor(?:a)?\s+|empresa\s+|fornecedor(?:a)?\s+|companhia\s+(?:de\s+)?)?(.+?)(?:\s+em\s+\d|\?|$)",
        r"\brealizado[s]?\s+para\s+(?:o\s+|a\s+)?(?:credor\s+)?(.+?)(?:\s+em\s+\d|\?|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text_n)
        if m:
            raw = m.group(1).strip()
            cleaned = _clean_entity_name(raw)
            if cleaned and len(cleaned) >= 2:
                return cleaned
    return None


def _extract_natureza(text_n: str) -> Optional[str]:
    """Extrai natureza de despesa."""
    patterns = [
        r"\bnatureza\s+(?:de\s+)?despesa\s+(.+?)(?:\s+em\s+\d|\?|$)",
        r"\bem\s+(di[aá]rias?(?:\s+(?:civil|militar))?)\b",
        r"\bem\s+(material\s+permanente)\b",
        r"\bem\s+(servicos?\s+de\s+terceiros)\b",
        r"\bem\s+(obriga[cç][oõ]es\s+\w+)\b",
    ]
    for pat in patterns:
        m = re.search(pat, text_n)
        if m:
            return _clean_entity_name(m.group(1))
    return None


def _extract_unidade(text_n: str) -> Optional[str]:
    """Extrai unidade orçamentária."""
    patterns = [
        r"\bunidade\s+or[cç]ament[aá]ria\s+(.+?)(?:\s+em\s+\d|\?|$)",
        r"\bpela?\s+(.+?)(?:\s+em\s+\d|\?|$)",
        r"\bd[aoe]\s+(.+?)(?:\s+em\s+\d|\?|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text_n)
        if m:
            raw = _clean_entity_name(m.group(1))
            if raw and len(raw) >= 2:
                return raw
    return None


def extract_entity_heuristic(text_raw: str, df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """Extrai entidade da pergunta. Retorna (entity_col, entity_text, evidence)."""
    text_n = norm_text(text_raw)

    # 1. Credor (padrão mais específico)
    credor = _extract_credor(text_n)
    if credor:
        return "razaoSocialCredor", credor, {"method": "regex_credor", "entity_text": credor}

    # 2. Natureza de despesa
    natureza = _extract_natureza(text_n)
    if natureza:
        return "dsNaturezaDespesa", natureza, {"method": "regex_natureza", "entity_text": natureza}

    # 3. Unidade orçamentária (apenas se há keyword "pela/da/do" + sigla curta)
    # Evitar falsos positivos - só se parece ser sigla ou nome de órgão
    unidade = _extract_unidade(text_n)
    if unidade:
        # Verificar se parece ser uma sigla (curta) ou se está nos aliases
        aliases = df.attrs.get("entity_aliases", {})
        un_norm = norm_text(unidade)
        is_known_alias = False
        for col, col_aliases in aliases.items():
            if isinstance(col_aliases, dict) and un_norm in col_aliases:
                is_known_alias = True
                return col, unidade, {"method": "alias_keyword", "entity_col": col, "entity_text": unidade}
        if len(unidade) <= 8:  # Sigla curta
            return "descUnidadeOrcamentaria", unidade, {"method": "regex_unidade_sigla", "entity_text": unidade}

    # 4. Fallback: procurar aliases conhecidos no texto
    aliases = df.attrs.get("entity_aliases", {})
    # Prioridade: razaoSocialCredor > descUnidadeOrcamentaria > dsNaturezaDespesa > outros
    priority_cols = ["razaoSocialCredor", "descUnidadeOrcamentaria", "dsNaturezaDespesa",
                     "paoe", "descricaoFuncao", "fonteRecurso"]
    for col in priority_cols:
        col_aliases = aliases.get(col, {})
        if not isinstance(col_aliases, dict):
            continue
        # Tentar aliases do mais longo ao mais curto para evitar matches parciais
        sorted_aliases = sorted(col_aliases.keys(), key=len, reverse=True)
        for alias_key in sorted_aliases:
            if len(alias_key) >= 3 and alias_key in text_n:
                return col, col_aliases[alias_key], {"method": "alias_scan", "entity_col": col, "alias_key": alias_key}

    return None, None, {"method": "none"}


# ============================================================
# Resolução de Entidades
# ============================================================
_TFIDF_CACHE: Dict[Tuple, Any] = {}


def _stable_hash(norms: List[str]) -> str:
    sample = (norms[:25] + norms[-25:]) if len(norms) >= 50 else norms
    return hashlib.md5("|".join(sample).encode("utf-8")).hexdigest()


def _get_tfidf_scorer(entity_col: str, norms: List[str]):
    cache_key = (entity_col, len(norms), _stable_hash(norms))
    if cache_key not in _TFIDF_CACHE:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True)
        matrix = vectorizer.fit_transform(norms)
        _TFIDF_CACHE[cache_key] = (vectorizer, matrix)
    return _TFIDF_CACHE[cache_key]


def _get_entity_index(df: pd.DataFrame, col: str) -> Dict[str, List]:
    idx = df.attrs.get("entity_index")
    if isinstance(idx, dict) and col in idx:
        values = idx[col].get("values")
        norms = idx[col].get("norms")
        if isinstance(values, list) and isinstance(norms, list) and len(values) == len(norms):
            return {"values": values, "norms": norms}
    if col not in df.columns:
        return {"values": [], "norms": []}
    vals = df[col].astype("string").dropna().unique().tolist()
    vals = [str(v) for v in vals if str(v).strip() and str(v).lower() != "nan"]
    norms = [norm_text(v) for v in vals]
    return {"values": vals, "norms": norms}


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return max(0.90, SequenceMatcher(None, a, b).ratio())
    return SequenceMatcher(None, a, b).ratio()


def _token_match_score(query_norm: str, candidate_norm: str) -> float:
    """Pontua com base em quantos tokens da query aparecem no candidato."""
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", query_norm))
    c_tokens = set(re.findall(r"[a-z0-9]{2,}", candidate_norm))
    if not q_tokens:
        return 0.0
    overlap = q_tokens & c_tokens
    if not overlap:
        return 0.0
    # Proporção de tokens da query que estão no candidato
    recall = len(overlap) / len(q_tokens)
    # Proporção de tokens do candidato que são da query (precision)
    precision = len(overlap) / len(c_tokens) if c_tokens else 0.0
    # F1-like score
    if recall + precision == 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def _resolve_alias_to_real_value(canonical: str, values: List[str]) -> Optional[str]:
    if canonical in values:
        return canonical
    cn = norm_text(canonical)
    for v in values:
        if norm_text(v) == cn:
            return v
    cn_tokens = set(re.findall(r"[a-z0-9]{3,}", cn))
    if cn_tokens:
        for v in values:
            v_tokens = set(re.findall(r"[a-z0-9]{3,}", norm_text(v)))
            if cn_tokens.issubset(v_tokens):
                return v
    for v in values:
        vn = norm_text(v)
        if cn in vn or vn in cn:
            return v
    return None


def _core_resolve_entity(df: pd.DataFrame, entity_col: str, entity_text: str,
                         force_exact_match: bool = False) -> Dict[str, Any]:
    idx = _get_entity_index(df, entity_col)
    values = idx["values"]
    norms = idx["norms"]
    q_raw = str(entity_text).strip()
    q = norm_text(q_raw)

    if not q:
        return {"status": "not_found", "reason": "empty", "entity_col": entity_col,
                "entity_text": q_raw, "matches_display": []}
    if not values:
        return {"status": "not_found", "reason": "no_values", "entity_col": entity_col,
                "entity_text": q_raw, "matches_display": []}

    # Force exact
    if force_exact_match:
        if q_raw in values:
            return {"status": "ok", "entity_col": entity_col, "entity_text": q_raw,
                    "chosen_value": q_raw, "chosen_score": 1.0, "matches_display": [q_raw]}
        exact = [i for i, nv in enumerate(norms) if nv == q]
        if len(exact) == 1:
            return {"status": "ok", "entity_col": entity_col, "entity_text": q_raw,
                    "chosen_value": values[exact[0]], "chosen_score": 1.0, "matches_display": [values[exact[0]]]}
        return {"status": "not_found", "reason": "force_exact_no_match", "entity_col": entity_col,
                "entity_text": q_raw, "matches_display": []}

    # Aliases
    aliases = df.attrs.get("entity_aliases", {})
    col_aliases = aliases.get(entity_col, {})
    if isinstance(col_aliases, dict):
        canonical = col_aliases.get(q) or col_aliases.get(q_raw) or col_aliases.get(norm_text(q_raw))
        if isinstance(canonical, str):
            real = _resolve_alias_to_real_value(canonical, values)
            if real:
                return {"status": "ok", "method": "alias", "entity_col": entity_col,
                        "entity_text": q_raw, "chosen_value": real, "chosen_score": 1.0,
                        "matches_display": [real]}

    # Exact raw
    if q_raw in values:
        return {"status": "ok", "entity_col": entity_col, "entity_text": q_raw,
                "chosen_value": q_raw, "chosen_score": 1.0, "matches_display": [q_raw]}

    # Exact normalized
    exact = [i for i, nv in enumerate(norms) if nv == q]
    if exact:
        matches = list(dict.fromkeys(values[i] for i in exact[:FUZZY_MAX_OPTIONS]))
        return {"status": "ok", "entity_col": entity_col, "entity_text": q_raw,
                "chosen_value": matches[0], "chosen_score": 1.0, "matches_display": matches}

    # Token match: se todos tokens da query estão no candidato
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", q))
    if q_tokens and len(q_tokens) >= 2:
        token_matches = []
        for i, nv in enumerate(norms):
            c_tokens = set(re.findall(r"[a-z0-9]{2,}", nv))
            if q_tokens.issubset(c_tokens):
                score = _token_match_score(q, nv)
                token_matches.append((score, i))
        if len(token_matches) == 1:
            return {"status": "ok", "method": "token_unique", "entity_col": entity_col,
                    "entity_text": q_raw, "chosen_value": values[token_matches[0][1]],
                    "chosen_score": 0.95, "matches_display": [values[token_matches[0][1]]]}
        if token_matches:
            token_matches.sort(reverse=True, key=lambda x: x[0])
            best_s = token_matches[0][0]
            second_s = token_matches[1][0] if len(token_matches) > 1 else 0.0
            if best_s >= 0.6 and best_s - second_s >= 0.10:
                return {"status": "ok", "method": "token_best", "entity_col": entity_col,
                        "entity_text": q_raw, "chosen_value": values[token_matches[0][1]],
                        "chosen_score": 0.93, "matches_display": [values[token_matches[0][1]]]}

    # Containment
    cont = [i for i, nv in enumerate(norms) if q in nv or nv in q]
    if len(cont) == 1:
        return {"status": "ok", "method": "containment", "entity_col": entity_col,
                "entity_text": q_raw, "chosen_value": values[cont[0]],
                "chosen_score": 0.92, "matches_display": [values[cont[0]]]}

    # TF-IDF / Fuzzy
    scored: List[Tuple[float, int]] = []
    if SKLEARN_AVAILABLE and len(norms) > 0:
        try:
            vectorizer, matrix = _get_tfidf_scorer(entity_col, norms)
            sims = cosine_similarity(vectorizer.transform([q]), matrix).flatten()
            for i, s in enumerate(sims):
                if s > 0.1:
                    scored.append((float(s), i))
            scored.sort(reverse=True, key=lambda x: x[0])
        except Exception:
            for i, nv in enumerate(norms):
                s = _similarity(q, nv)
                if s > 0.3:
                    scored.append((s, i))
            scored.sort(reverse=True, key=lambda x: x[0])
    else:
        for i, nv in enumerate(norms):
            s = _similarity(q, nv)
            if s > 0.3:
                scored.append((s, i))
        scored.sort(reverse=True, key=lambda x: x[0])

    # Boost containment candidates
    if cont:
        cont_set = set(cont)
        boosted = []
        for s, i in scored:
            if i in cont_set:
                boosted.append((max(s, 0.80), i))
            else:
                boosted.append((s, i))
        boosted.sort(reverse=True, key=lambda x: x[0])
        scored = boosted

    top = scored[:FUZZY_MAX_OPTIONS]
    if not top:
        return {"status": "not_found", "reason": "no_candidates", "entity_col": entity_col,
                "entity_text": q_raw, "matches_display": []}

    top_values = [values[i] for _, i in top]
    top_scores = [float(s) for s, _ in top]
    best_s, best_i = top[0]
    second_s = top[1][0] if len(top) > 1 else 0.0
    margin = best_s - second_s

    if best_s >= FUZZY_AUTO_PICK_MIN_SCORE and margin >= FUZZY_AUTO_PICK_MIN_MARGIN:
        return {"status": "ok", "method": "auto_pick", "entity_col": entity_col,
                "entity_text": q_raw, "chosen_value": values[best_i], "chosen_score": best_s,
                "matches_display": [values[best_i]], "top_values": top_values, "top_scores": top_scores}

    if best_s >= FUZZY_MIN_ACCEPT_SCORE:
        return {"status": "ambiguous", "entity_col": entity_col, "entity_text": q_raw,
                "matches_display": top_values, "top_scores": top_scores,
                "best_score": best_s, "score_margin": margin}

    return {"status": "not_found", "entity_col": entity_col, "entity_text": q_raw,
            "matches_display": [], "best_score": best_s}


def resolve_entity(df: pd.DataFrame, entity_col: str, entity_text: str,
                   force_exact_match: bool = False) -> Dict[str, Any]:
    """Resolve entidade na coluna indicada, com fallback para aliases e busca global."""
    # 1. Tentar na coluna indicada
    res = _core_resolve_entity(df, entity_col, entity_text, force_exact_match)
    if res.get("status") == "ok":
        return res
    if force_exact_match:
        return res

    # 2. Tentar aliases em TODAS as colunas (busca por alias normalizado)
    q = norm_text(entity_text)
    aliases = df.attrs.get("entity_aliases", {})
    # Prioridade: coluna indicada primeiro, depois razaoSocialCredor, etc.
    priority = [entity_col, "razaoSocialCredor", "descUnidadeOrcamentaria",
                "dsNaturezaDespesa", "paoe", "descricaoFuncao", "fonteRecurso"]
    seen_cols = set()
    for col in priority:
        if col in seen_cols:
            continue
        seen_cols.add(col)
        col_aliases = aliases.get(col, {})
        if not isinstance(col_aliases, dict):
            continue
        canonical = col_aliases.get(q)
        if canonical:
            idx = _get_entity_index(df, col)
            real = _resolve_alias_to_real_value(canonical, idx["values"])
            if real:
                return {"status": "ok", "method": "global_alias", "entity_col": col,
                        "entity_text": entity_text, "chosen_value": real,
                        "chosen_score": 1.0, "matches_display": [real]}

    # 3. Busca fuzzy em outras colunas (prioridade: credor > unidade > natureza)
    search_cols = [c for c in priority if c != entity_col and c in (df.attrs.get("entity_cols") or [])]
    for col in search_cols:
        r = _core_resolve_entity(df, col, entity_text, False)
        if r.get("status") == "ok" and r.get("chosen_score", 0) >= 0.90:
            return {**r, "entity_col": col, "method": f"global_fallback->{col}"}

    # Se a coluna original retornou ambíguo, retornar isso
    if res.get("status") == "ambiguous":
        return res
    return res


# ============================================================
# Validação e normalização
# ============================================================
def _coerce_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        if isinstance(x, bool):
            return None
        return int(x)
    except Exception:
        return None


def validate_and_normalize_spec(spec: Dict[str, Any]) -> Tuple[Optional[QuerySpec], Optional[str]]:
    if not isinstance(spec, dict):
        return None, "spec_not_dict"
    intent = spec.get("intent")
    if intent not in ALLOWED_INTENTS:
        return None, "invalid_intent"
    metric = spec.get("metric")
    if metric is not None and metric not in ALLOWED_METRICS:
        return None, "invalid_metric"
    qs = QuerySpec(
        intent=intent, metric=metric,
        year=_coerce_int(spec.get("year")), month=_coerce_int(spec.get("month")),
        entity_col=spec.get("entity_col"), entity_text=spec.get("entity_text"),
        metric_a=spec.get("metric_a"), metric_b=spec.get("metric_b"),
        metric_num=spec.get("metric_num"), metric_den=spec.get("metric_den"),
        group_col=spec.get("group_col"), top_n=_coerce_int(spec.get("top_n")),
        limit=_coerce_int(spec.get("limit")),
        force_exact_match=bool(spec.get("force_exact_match", False)),
    )
    if qs.entity_col is not None and qs.entity_col not in ALLOWED_ENTITY_COLS:
        return None, "invalid_entity_col"
    if qs.group_col is not None and qs.group_col not in ALLOWED_GROUP_COLS:
        return None, "invalid_group_col"
    if qs.intent == "diff":
        if qs.metric_a not in ALLOWED_METRICS or qs.metric_b not in ALLOWED_METRICS:
            return None, "invalid_diff_metrics"
    if qs.intent == "ratio":
        if qs.metric_num not in ALLOWED_METRICS or qs.metric_den not in ALLOWED_METRICS:
            return None, "invalid_ratio_metrics"
    if qs.intent in ("topn_sum", "list"):
        if not qs.metric:
            qs.metric = "totalPago"
        if qs.intent == "topn_sum" and (qs.group_col is None or qs.top_n is None or qs.top_n <= 0):
            return None, "invalid_topn_params"
        if qs.intent == "list" and qs.group_col is None:
            qs.group_col = qs.entity_col or "razaoSocialCredor"
    return qs, None


# ============================================================
# Execução
# ============================================================
def _apply_time_filters(df: pd.DataFrame, year: Optional[int], month: Optional[int]) -> Tuple[pd.DataFrame, Dict]:
    d = df
    ev = {"year": year, "month": month}
    if year is not None:
        if "codExercicioNum" in d.columns:
            d = d[pd.to_numeric(d["codExercicioNum"], errors="coerce") == year]
            ev["year_col"] = "codExercicioNum"
        elif "codExercicio" in d.columns:
            d = d[pd.to_numeric(d["codExercicio"], errors="coerce") == year]
            ev["year_col"] = "codExercicio"
    if month is not None:
        if "mesEmpenhoNum" in d.columns:
            d = d[pd.to_numeric(d["mesEmpenhoNum"], errors="coerce") == month]
            ev["month_col"] = "mesEmpenhoNum"
    ev["rows_after"] = int(len(d))
    return d, ev


def execute_query(df: pd.DataFrame, spec: QuerySpec, resolved_value: Optional[str]) -> Tuple[Any, Dict]:
    d, time_ev = _apply_time_filters(df, spec.year, spec.month)
    applied = []
    if spec.year:
        applied.append(f"ano: {spec.year}")
    if spec.month:
        applied.append(f"mês: {MONTH_NAMES.get(spec.month, str(spec.month))}")
    if spec.entity_col and resolved_value and spec.entity_col in d.columns:
        d = d[d[spec.entity_col].astype("string") == str(resolved_value)]
        short = resolved_value[:60] + ("..." if len(resolved_value) > 60 else "")
        applied.append(f"{spec.entity_col}: {short}")

    ev = {"time_filters": time_ev, "rows_after_entity": int(len(d)), "applied_filters": applied}

    def safe_sum(col):
        if col not in d.columns:
            return 0.0
        return float(pd.to_numeric(d[col], errors="coerce").fillna(0.0).sum())

    if spec.intent == "sum":
        val = safe_sum(spec.metric) if spec.metric else 0.0
        ev["aggregation"] = {"type": "sum", "metric": spec.metric}
        return val, ev

    if spec.intent == "diff":
        a = safe_sum(spec.metric_a) if spec.metric_a else 0.0
        b = safe_sum(spec.metric_b) if spec.metric_b else 0.0
        ev["aggregation"] = {"type": "diff"}
        return a - b, ev

    if spec.intent == "ratio":
        num = safe_sum(spec.metric_num) if spec.metric_num else 0.0
        den = safe_sum(spec.metric_den) if spec.metric_den else 0.0
        ev["aggregation"] = {"type": "ratio"}
        return (num / den * 100.0) if den != 0 else 0.0, ev

    if spec.intent == "topn_sum":
        metric = spec.metric or "totalPago"
        gc = spec.group_col
        n = spec.top_n or 3
        if metric not in d.columns or gc not in d.columns:
            return 0.0, {"error": "invalid_topn"}
        g = d.groupby(gc, observed=True)[metric].apply(
            lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).sum()
        ).nlargest(n).reset_index()
        g.columns = [gc, metric]
        ui = {
            "kind": "listing",
            "summary": {"count_shown": len(g), "count_total": len(d.groupby(gc, observed=True)),
                         "grain": gc, "metric_label": _get_metric_name(metric)},
            "filters": {"filters": applied},
            "table": {"columns": list(g.columns), "rows": g.to_dict(orient="records")},
        }
        ev["ui"] = ui
        return float(g[metric].sum()), ev

    if spec.intent == "list":
        metric = spec.metric or "totalPago"
        gc = spec.group_col or "razaoSocialCredor"
        limit = spec.limit or 10
        if gc not in d.columns:
            return 0.0, {"error": "invalid_list_col"}
        grouped = d.groupby(gc, observed=True)[metric].apply(
            lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).sum()
        ).sort_values(ascending=False).head(limit).reset_index()
        grouped.columns = [gc, metric]
        ui = {
            "kind": "listing",
            "summary": {"count_shown": len(grouped), "count_total": len(d[gc].unique()),
                         "grain": gc, "metric_label": _get_metric_name(metric)},
            "filters": {"filters": applied},
            "table": {"columns": list(grouped.columns), "rows": grouped.to_dict(orient="records")},
        }
        ev["ui"] = ui
        return 0.0, ev

    return 0.0, {"error": "not_implemented"}


# ============================================================
# Formatação
# ============================================================
def format_money_br(v: float) -> str:
    s = f"{float(v):,.2f}"
    return "R$ " + s.replace(",", "X").replace(".", ",").replace("X", ".")


def format_pct(v: float) -> str:
    return f"{float(v):.2f}%".replace(".", ",")


def _get_metric_name(metric: Optional[str]) -> str:
    return {"totalPago": "pago", "totalEmpenhado": "empenhado", "totalLiquidado": "liquidado"}.get(metric or "", "valor")


def _format_answer(value: Any, spec: QuerySpec, resolved_value: Optional[str] = None) -> str:
    mn = _get_metric_name(spec.metric)
    tc = ""
    if spec.year and spec.month:
        tc = f"Em {MONTH_NAMES.get(spec.month, str(spec.month))} de {spec.year}"
    elif spec.year:
        tc = f"No ano de {spec.year}"
    elif spec.month:
        tc = f"No mês de {MONTH_NAMES.get(spec.month, str(spec.month))}"
    else:
        tc = "No período disponível"
    ec = ""
    if resolved_value:
        short = resolved_value[:60] + ("..." if len(resolved_value) > 60 else "")
        ec = f", para {short}"
    if spec.intent == "ratio":
        return f"{tc}{ec}, o percentual de execução ({mn}) foi de {format_pct(value)}."
    if spec.intent in ("list", "topn_sum"):
        return f"{tc}{ec}, segue o resultado:"
    if spec.intent == "diff":
        return f"{tc}{ec}, a diferença entre {_get_metric_name(spec.metric_a)} e {_get_metric_name(spec.metric_b)} foi de {format_money_br(value)}."
    return f"{tc}{ec}, o total {mn} foi de {format_money_br(value)}."


# ============================================================
# Heurística
# ============================================================
def build_spec_heuristic(pergunta: str, df: pd.DataFrame) -> Tuple[QuerySpec, Dict, float]:
    t0 = time.time()
    text_n = norm_text(pergunta)
    intent = infer_intent(text_n)
    metric = infer_metric(text_n)
    year = parse_year(text_n, df)
    month = parse_month(text_n)
    ent_col, ent_text, ent_ev = extract_entity_heuristic(pergunta, df)

    spec = QuerySpec(intent=intent, metric=metric, year=year, month=month,
                     entity_col=ent_col, entity_text=ent_text)

    if intent == "diff":
        if re.search(r"empenh.*liquidado|liquidado.*empenh", text_n):
            spec.metric_a, spec.metric_b = "totalEmpenhado", "totalLiquidado"
        elif re.search(r"empenh.*pago|pago.*empenh", text_n):
            spec.metric_a, spec.metric_b = "totalEmpenhado", "totalPago"
        elif re.search(r"liquidado.*pago|pago.*liquidado", text_n):
            spec.metric_a, spec.metric_b = "totalLiquidado", "totalPago"
        else:
            spec.metric_a, spec.metric_b = "totalEmpenhado", "totalLiquidado"
    if intent == "ratio":
        spec.metric_num, spec.metric_den = "totalPago", "totalEmpenhado"
    if intent == "topn_sum":
        spec.metric = metric or "totalPago"
        spec.group_col = infer_group_col(text_n) or "razaoSocialCredor"
        spec.top_n = infer_top_n(text_n) or 3
    if intent == "list":
        spec.metric = metric or "totalPago"
        spec.group_col = infer_group_col(text_n) or "razaoSocialCredor"
        spec.limit = infer_limit(text_n, intent)

    conf = 1.0
    ev = {"parser": "heuristic", "timing": round(time.time() - t0, 4), "entity": ent_ev}
    if spec.intent in {"sum", "topn_sum", "list"} and not spec.metric:
        conf -= 0.35
    return spec, ev, max(0.0, min(1.0, conf))


# ============================================================
# LLM
# ============================================================
def _llm_available() -> bool:
    if not DEEPSEEK_API_KEY:
        return False
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        return True
    except Exception:
        return False


def _extract_first_json_object(s: str) -> Optional[dict]:
    try:
        obj = json.loads(s.strip())
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    return None


def llm_spec_from_question(pergunta: str, df: pd.DataFrame) -> Tuple[Optional[QuerySpec], Dict]:
    if not _llm_available():
        return None, {"parser": "llm", "error": "unavailable"}
    t0 = time.time()
    payload = {
        "task": "Parse the user question into a QuerySpec JSON.",
        "allowed": {
            "intents": sorted(ALLOWED_INTENTS),
            "metrics": sorted(ALLOWED_METRICS),
            "entity_cols": sorted(ALLOWED_ENTITY_COLS),
        },
        "user_question": pergunta,
    }
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage
    llm = ChatOpenAI(
        model=os.getenv("CHAT_MODEL", "deepseek-chat"),
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        temperature=0, max_tokens=800, request_timeout=45,
    )
    try:
        resp = llm.invoke([SystemMessage(content="Return ONLY valid JSON."),
                           HumanMessage(content=_safe_json_dumps(payload))])
        content = getattr(resp, "content", str(resp))
    except Exception as e:
        return None, {"parser": "llm", "error": str(e)[:200]}
    j = _extract_first_json_object(content)
    if not j:
        return None, {"parser": "llm", "error": "no_json"}
    qs, err = validate_and_normalize_spec(j)
    if err:
        return None, {"parser": "llm", "error": err}
    return qs, {"parser": "llm", "timing": round(time.time() - t0, 4)}


# ============================================================
# Função principal
# ============================================================
def perguntar(pergunta: str, df: pd.DataFrame, exemplos: Optional[List[dict]] = None,
              retornar_codigo: bool = False, usar_agente_fallback: bool = True,
              debug: bool = False, spec_override: Optional[Dict[str, Any]] = None):
    t0 = time.time()

    spec_h, ev_h, conf = build_spec_heuristic(pergunta, df)

    # Apply overrides
    if isinstance(spec_override, dict) and spec_override:
        for k in ["intent", "metric", "year", "month", "entity_col", "entity_text",
                   "metric_a", "metric_b", "metric_num", "metric_den",
                   "group_col", "top_n", "limit"]:
            if k in spec_override and spec_override[k] is not None:
                setattr(spec_h, k, spec_override[k])
        if spec_override.get("force_exact_match"):
            spec_h.force_exact_match = True

    used_parser = "heuristic"
    llm_ev = {}
    spec = spec_h

    if conf < 0.70 and usar_agente_fallback and _llm_available():
        spec_llm, llm_ev = llm_spec_from_question(pergunta, df)
        if spec_llm is not None:
            spec = spec_llm
            used_parser = "llm"

    # Validate
    sd = asdict(spec)
    sv = {k: sd.get(k) for k in [
        "intent", "metric", "year", "month", "entity_col", "entity_text",
        "metric_a", "metric_b", "metric_num", "metric_den",
        "group_col", "top_n", "limit", "force_exact_match"
    ]}
    spec_valid, err = validate_and_normalize_spec(sv)
    if err:
        answer = "Não consegui interpretar sua pergunta."
        debug_obj = {"ok": False, "error": err, "spec": sv}
        return (answer, _safe_json_dumps(debug_obj)) if retornar_codigo else answer

    spec = spec_valid
    resolved_value = None
    entity_ev = {}

    if spec.entity_col and spec.entity_text:
        entity_ev = resolve_entity(df, spec.entity_col, spec.entity_text, spec.force_exact_match)

        if entity_ev.get("status") == "ambiguous":
            options = entity_ev.get("matches_display", [])
            pending = {
                "slot": entity_ev.get("entity_col", spec.entity_col),
                "options": options,
                "question": pergunta,
                "spec": sv,
            }
            ui = {"kind": "disambiguation", "pending": pending}
            debug_obj = {"ok": False, "spec": sv, "ui": ui, "pending": pending,
                         "evidence": {"entity_resolution": entity_ev}}
            answer = "Encontrei mais de uma opção. Escolha uma:"
            return (answer, _safe_json_dumps(debug_obj)) if retornar_codigo else answer

        if entity_ev.get("status") == "not_found":
            answer = f"Não encontrei '{spec.entity_text}' nos dados disponíveis."
            debug_obj = {"ok": False, "spec": sv, "evidence": entity_ev}
            return (answer, _safe_json_dumps(debug_obj)) if retornar_codigo else answer

        resolved_value = entity_ev.get("chosen_value")
        if entity_ev.get("entity_col") and entity_ev["entity_col"] != spec.entity_col:
            spec.entity_col = entity_ev["entity_col"]

    # Execute
    try:
        value, exec_ev = execute_query(df, spec, resolved_value)
    except Exception as e:
        answer = f"Erro ao executar consulta: {e}"
        debug_obj = {"ok": False, "error": str(e), "spec": sv}
        return (answer, _safe_json_dumps(debug_obj)) if retornar_codigo else answer

    answer = _format_answer(value, spec, resolved_value)

    ui = exec_ev.get("ui")
    if not ui:
        if spec.intent == "sum":
            ui = {
                "kind": "total",
                "summary": {"metric_label": _get_metric_name(spec.metric), "metric_value": value},
                "filters": {"filters": exec_ev.get("applied_filters", [])},
            }
        elif spec.intent == "diff":
            ui = {
                "kind": "total",
                "summary": {"metric_label": f"Diferença ({_get_metric_name(spec.metric_a)} - {_get_metric_name(spec.metric_b)})", "metric_value": value},
                "filters": {"filters": exec_ev.get("applied_filters", [])},
            }
        elif spec.intent == "ratio":
            ui = {
                "kind": "total",
                "summary": {"metric_label": "Execução (%)", "metric_value": format_pct(value)},
                "filters": {"filters": exec_ev.get("applied_filters", [])},
            }

    debug_obj = {
        "ok": True, "spec": sv, "ui": ui,
        "evidence": {"parser": used_parser, "entity_resolution": entity_ev,
                     "execution": exec_ev, "resolved_value": resolved_value},
        "timing_sec": round(time.time() - t0, 4),
    }
    return (answer, _safe_json_dumps(debug_obj)) if retornar_codigo else answer


# ============================================================
# Persistência
# ============================================================
def carregar_exemplos() -> List[dict]:
    try:
        if os.path.exists(EXEMPLOS_PATH):
            with open(EXEMPLOS_PATH, "r", encoding="utf-8") as f:
                return json.load(f) or []
    except Exception:
        pass
    return []


def salvar_exemplo(pergunta: str, resposta: str, codigo: str = "") -> None:
    os.makedirs(TRAINING_DIR, exist_ok=True)
    ex = carregar_exemplos()
    ex.append({"pergunta": pergunta, "resposta": resposta, "artefato": codigo, "ts": time.time()})
    with open(EXEMPLOS_PATH, "w", encoding="utf-8") as f:
        json.dump(ex, f, ensure_ascii=False, indent=2)


def carregar_golden_dataset() -> List[dict]:
    out = []
    for path in [GOLDEN_JSONL_PATH, GOLDEN_JSON_PATH]:
        try:
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                if path.endswith(".jsonl"):
                    for line in f:
                        if line.strip():
                            try:
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    out.append(obj)
                            except Exception:
                                pass
                else:
                    obj = json.load(f)
                    if isinstance(obj, list):
                        out.extend([x for x in obj if isinstance(x, dict)])
        except Exception:
            pass
    return out


if __name__ == "__main__":
    from _etl_ import carregar_dados
    df = carregar_dados("data/despesa_2025.csv")
    print("Pronto. Digite 'sair' para encerrar.\n")
    while True:
        try:
            p = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if p.lower() in ("sair", "exit", "quit"):
            break
        resp, debug = perguntar(p, df, retornar_codigo=True, usar_agente_fallback=True)
        print(f"Bot: {resp}\n")
