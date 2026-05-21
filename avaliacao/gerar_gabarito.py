"""
SCRIPT — Gerador de Pool de Gabarito (2025) com expected_spec, ambiguidades, typos e LLM Paraphrasing
(versão com suporte explícito a DESAMBIGUAÇÃO AUTOMÁTICA "force exact match")

Execução padrão:
  python avaliacao/gerar_gabarito.py --csv data/despesa_2025.csv

Execução com paráfrase LLM (Testar robustez do parser determinístico):
  python avaliacao/gerar_gabarito.py --csv data/despesa_2025.csv --usar_llm --llm_rate 1.0

python avaliacao/gerar_gabarito.py --csv data/despesa_2025.csv --usar_llm --llm_rate 1.0  
"""

import os
import sys
import re
import json
import time
import random
import argparse
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

# Configuração de LLM para paráfrase
from dotenv import load_dotenv
load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

def init_llm():
    if not DEEPSEEK_API_KEY:
        return None
    try:
        from langchain_openai import ChatOpenAI
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        model = os.getenv("CHAT_MODEL", "deepseek-chat")
        return ChatOpenAI(
            model=model,
            api_key=DEEPSEEK_API_KEY,
            base_url=base_url,
            temperature=0.7, 
            max_tokens=200,
            timeout=15, # EVITA TRAVAMENTO: Se a API não responder em 15s, segue o fluxo
            max_retries=2
        )
    except Exception as e:
        print(f"⚠️ Falha ao inicializar LLM para paráfrase: {e}")
        return None

llm = init_llm()

def parafrasear_com_llm(pergunta: str) -> str:
    """Usa a LLM para reescrever a pergunta de forma natural."""
    if not llm:
        return pergunta
    
    prompt = f"""Você atua em um projeto de avaliação de linguagem natural.
Sua tarefa é reescrever a pergunta orçamentária a seguir como se fosse um cidadão comum ou jornalista de Roraima fazendo uma consulta a um chatbot.

REGRAS:
1. Mantenha EXATAMENTE os valores numéricos (ano, mês) e os nomes das entidades (órgãos, credores, programas, etc).
2. Substitua a estrutura formal por fala coloquial e variada.
   - Ex: Em vez de 'Qual o total pago pela unidade orçamentária X', use 'Quanto foi parar na conta do órgão X', 'Qual foi a despesa da secretaria X', ou 'Quanto o X gastou'.
3. Responda APENAS com a nova pergunta, sem aspas, explicações ou marcadores.

Pergunta original: {pergunta}"""

    try:
        from langchain_core.messages import HumanMessage
        resp = llm.invoke([HumanMessage(content=prompt)])
        nova_pergunta = str(getattr(resp, "content", resp)).strip().strip('"').strip("'")
        if len(nova_pergunta) > 10 and "error" not in nova_pergunta.lower():
            return nova_pergunta
    except Exception as e:
        # Se for erro de quota (rate limit), avisa no terminal e dá uma pausa para a API respirar
        if "429" in str(e) or "rate limit" in str(e).lower():
            print(f"\n⚠️ Limite da API atingido. Pausando por 5 segundos...")
            time.sleep(5)
        pass
    return pergunta

# raiz do repo para importar etl.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from etl import carregar_dados

SCHEMA_VERSION = 3

METRICS = ["totalPago", "totalEmpenhado", "totalLiquidado"]

ENTITY_COLS = {
    "orgao": "descUnidadeOrcamentaria",
    "funcao": "descricaoFuncao",
    "fonte": "fonteRecurso",
    "natureza": "dsNaturezaDespesa",
    "paoe": "paoe",
    "credor": "razaoSocialCredor",
}

MONTH_NAME = {
    1: "janeiro", 2: "fevereiro", 3: "março", 4: "abril",
    5: "maio", 6: "junho", 7: "julho", 8: "agosto",
    9: "setembro", 10: "outubro", 11: "novembro", 12: "dezembro",
}

STOP_TOKENS = {
    "de", "da", "do", "das", "dos", "a", "o", "as", "os",
    "para", "por", "na", "no", "em", "e",
    "servico", "servicos", "secretaria", "estado", "municipal", "fundo",
    "civil", "militar",
}

# -------------------------
# Util e Validação
# -------------------------
def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))

def norm(s: str) -> str:
    s = strip_accents(str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

def quote_py_str(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)

def is_valid_entity(v: Any) -> bool:
    if v is None: return False
    s = str(v).strip()
    if not s or s.lower() == "nan": return False
    return True

def ensure_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "codExercicio" in out.columns:
        out["codExercicioNum"] = pd.to_numeric(out["codExercicio"], errors="coerce")
    else:
        out["codExercicioNum"] = np.nan

    if "mesEmpenhoNum" in out.columns:
        out["mesEmpenhoNum"] = pd.to_numeric(out["mesEmpenhoNum"], errors="coerce")
    elif "mesEmpenho" in out.columns:
        out["mesEmpenhoNum"] = pd.to_numeric(out["mesEmpenho"], errors="coerce")
    else:
        out["mesEmpenhoNum"] = np.nan

    out["mesEmpenhoNum"] = out["mesEmpenhoNum"].astype("Int64")
    out["codExercicioNum"] = out["codExercicioNum"].astype("Int64")
    return out

def safe_sum(series: pd.Series) -> float:
    if series is None: return 0.0
    s = pd.to_numeric(series, errors="coerce")
    return float(s.fillna(0.0).sum())

def choose_months_for_entity(
    df: pd.DataFrame, entity_col: str, entity_value: str, metric: str, rng: random.Random, months_per_entity: int
) -> List[int]:
    sub = df[df[entity_col].astype("string") == str(entity_value)]
    if sub.empty: return []

    by_month = sub.groupby("mesEmpenhoNum", dropna=True, observed=True)[metric].sum()
    nonzero_months = [int(m) for m, v in by_month.items() if pd.notna(m) and float(v) != 0.0]
    any_months = [int(m) for m in sub["mesEmpenhoNum"].dropna().unique().tolist()]

    pool = nonzero_months if len(nonzero_months) >= 1 else any_months
    pool = sorted(set([m for m in pool if 1 <= int(m) <= 12]))

    if not pool: return []
    if len(pool) <= months_per_entity: return pool
    return rng.sample(pool, months_per_entity)

# NOVO: Filtro para limpar falsos negativos
def validar_canonical_values(items: List[Dict], df: pd.DataFrame) -> Tuple[List[Dict], int]:
    """
    Verifica se cada canonical_value realmente existe no DataFrame.
    Remove itens com canonical_value inválido antes de salvar o pool.
    """
    validos = []
    invalidos = 0
    
    # Pré-computa os valores únicos válidos para otimizar a busca O(1)
    valid_sets = {}
    for col in df.columns:
        valid_sets[col] = set(df[col].astype("string").dropna().unique())
        
    for item in items:
        ent = item.get("entity") or {}
        col = ent.get("entity_col")
        val = ent.get("canonical_value")
        
        if not col or not val:
            validos.append(item)  # Itens sem filtro de entidade são sempre válidos
            continue
            
        if col not in valid_sets:
            invalidos += 1
            continue
            
        if str(val) in valid_sets[col]:
            validos.append(item)
        else:
            invalidos += 1
            
    if invalidos > 0:
        print(f"\n⚠️  {invalidos} itens removidos por canonical_value inválido no CSV (Falsos Negativos prevenidos)")
        
    return validos, invalidos

# -------------------------
# Typos & Ambiguidade
# -------------------------
def _typo_low(s: str, rng: random.Random) -> str:
    t = strip_accents(s)
    t = re.sub(r"\s+", " ", t)
    if rng.random() < 0.3: t = t.replace(" ", "  ")
    return t

def _typo_med(s: str, rng: random.Random) -> str:
    t = s
    if len(t) < 4: return _typo_low(t, rng)
    ops = ["swap", "delete", "replace"]
    op = rng.choice(ops)
    i = rng.randint(1, len(t) - 2)

    if op == "swap" and i + 1 < len(t):
        t = t[:i] + t[i + 1] + t[i] + t[i + 2:]
    elif op == "delete":
        t = t[:i] + t[i + 1:]
    elif op == "replace":
        t = t[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + t[i + 1:]
    return t

def _typo_high(s: str, rng: random.Random) -> str:
    t = _typo_med(s, rng)
    return _typo_med(t, rng)

def apply_typo(s: str, rng: random.Random, severity: str) -> str:
    if severity == "low": return _typo_low(s, rng)
    if severity == "med": return _typo_med(s, rng)
    return _typo_high(s, rng)

def sample_severity(rng: random.Random, w_low=0.70, w_med=0.25, w_high=0.05) -> str:
    x = rng.random()
    if x < w_low: return "low"
    if x < w_low + w_med: return "med"
    return "high"

INTENT_WORDS = ["pago", "pagos", "pagamento", "empenhado", "empenhados", "liquidado", "liquidados", "diferença", "diferenca", "percentual", "execução", "execucao", "soma", "maiores", "top"]

def typo_on_intent_word(question: str, rng: random.Random, severity: str) -> Tuple[str, bool]:
    qn = norm(question)
    candidates = [w for w in INTENT_WORDS if w in qn]
    if not candidates: return question, False
    w = rng.choice(candidates)

    pattern = re.compile(re.escape(w), flags=re.IGNORECASE)
    m = pattern.search(question)
    if not m: return question, False

    orig = question[m.start():m.end()]
    mutated = apply_typo(orig, rng, severity)
    out = question[:m.start()] + mutated + question[m.end():]
    return out, True

def find_ambiguous_token_for_value(values: List[str], canonical: str, min_matches: int = 2, max_matches: int = 7) -> Optional[str]:
    norms_list = [norm(v) for v in values]
    canon_n = norm(canonical)
    canon_tokens = [t for t in re.split(r"[^a-z0-9]+", canon_n) if len(t) >= 4 and t not in STOP_TOKENS]
    
    if not canon_tokens: return None

    for tok in canon_tokens:
        cnt = sum(1 for vn in norms_list if tok in vn)
        if min_matches <= cnt <= max_matches:
            return tok
    return None

def count_contains_matches(values: List[str], token: str) -> List[str]:
    tok = norm(token)
    return [v for v in values if tok in norm(v)]

# -------------------------
# Builders de itens
# -------------------------
def make_expected_spec(intent: str, metric: Optional[str] = None, year: int = 2025, month: Optional[int] = None, entity_col: Optional[str] = None, entity_text: Optional[str] = None, metric_a: Optional[str] = None, metric_b: Optional[str] = None, metric_num: Optional[str] = None, metric_den: Optional[str] = None, group_col: Optional[str] = None, top_n: Optional[int] = None) -> Dict[str, Any]:
    return {
        "intent": intent, "metric": metric, "year": str(year) if year is not None else None,
        "month": int(month) if month is not None else None, "entity_col": entity_col, "entity_text": entity_text,
        "metric_a": metric_a, "metric_b": metric_b, "metric_num": metric_num, "metric_den": metric_den,
        "group_col": group_col, "top_n": int(top_n) if top_n is not None else None,
    }

def make_entity_meta(entity_col: str, canonical_value: str, match: str = "exact") -> Dict[str, Any]:
    return {"entity_col": entity_col, "canonical_value": str(canonical_value), "match": match}

def build_force_exact_prompt(original_question: str, entity_col: str, canonical_value: str, year: int = 2025, month: Optional[int] = None) -> str:
    ent_col, ent_val = quote_py_str(entity_col), quote_py_str(canonical_value)
    if month is None:
        time_part, constraints = f"ano {year}", f"codExercicioNum == {year}"
    else:
        time_part, constraints = f"{MONTH_NAME[int(month)]} de {year}", f"codExercicioNum == {year} e mesEmpenhoNum == {int(month)}"

    return (
        "Desambiguação automática (sem menu):\n"
        f"- Considere exatamente df[{ent_col}] == {ent_val}\n"
        f"- Restrinja ao {time_part} ({constraints})\n"
        "- Refaça o cálculo e responda APENAS com o número final (sem listar opções).\n\n"
        f"Pergunta original: {original_question}"
    )

def compute_value_sum(df: pd.DataFrame, metric: str, entity_col: str, entity_value: str, year: int = 2025, month: Optional[int] = None) -> float:
    d = df[df["codExercicioNum"] == year]
    d = d[d[entity_col].astype("string") == str(entity_value)]
    if month is not None: d = d[d["mesEmpenhoNum"] == month]
    return safe_sum(d[metric]) if metric in d.columns else 0.0

def compute_value_diff(df: pd.DataFrame, entity_col: str, entity_value: str, metric_a: str, metric_b: str, year: int = 2025, month: Optional[int] = None) -> float:
    return float(compute_value_sum(df, metric_a, entity_col, entity_value, year, month) - compute_value_sum(df, metric_b, entity_col, entity_value, year, month))

def compute_value_ratio_pct(df: pd.DataFrame, entity_col: str, entity_value: str, metric_num: str, metric_den: str, year: int = 2025, month: Optional[int] = None) -> float:
    vnum = compute_value_sum(df, metric_num, entity_col, entity_value, year, month)
    vden = compute_value_sum(df, metric_den, entity_col, entity_value, year, month)
    return float((vnum / vden * 100.0) if vden and vden != 0.0 else 0.0)

def compute_topn_sum(df: pd.DataFrame, filter_col: str, filter_val: str, group_col: str, metric: str, n: int, year: int = 2025, month: Optional[int] = None) -> float:
    d = df[df["codExercicioNum"] == year]
    d = d[d[filter_col].astype("string") == str(filter_val)]
    if month is not None: d = d[d["mesEmpenhoNum"] == month]
    if d.empty or metric not in d.columns or group_col not in d.columns: return 0.0
    
    grouped = d.groupby(group_col, observed=True)[metric].sum()
    if grouped.empty: return 0.0
    try:
        return float(grouped.nlargest(n).sum())
    except:
        return float(grouped.sort_values(ascending=False).head(n).sum())

def build_question_sum(metric: str, entity_kind: str, entity_value_in_question: str, year: int = 2025, month: Optional[int] = None) -> str:
    label = {"totalPago": "total pago", "totalEmpenhado": "total empenhado", "totalLiquidado": "total liquidado"}.get(metric, metric)

    if entity_kind == "orgao": base = f"Qual o {label} pela unidade orçamentária {entity_value_in_question}"
    elif entity_kind == "funcao": base = f"Qual o {label} na função orçamentária {entity_value_in_question}"
    elif entity_kind == "fonte": base = f"Qual o {label} com a fonte de recurso {entity_value_in_question}"
    elif entity_kind == "natureza": base = f"Qual o {label} na natureza de despesa {entity_value_in_question}"
    elif entity_kind == "paoe": base = f"Qual o {label} no programa {entity_value_in_question}"
    else: base = f"Quanto foi pago ao credor {entity_value_in_question}" if metric == "totalPago" else f"Qual o {label} ao credor {entity_value_in_question}"

    if month is not None: return f"{base} no mês de {MONTH_NAME[int(month)]} de {year}?"
    return f"{base} em {year}?"

def build_question_diff(entity_kind: str, entity_value_in_question: str, metric_a: str, metric_b: str, year: int = 2025, month: Optional[int] = None) -> str:
    label_a = {"totalPago": "pago", "totalEmpenhado": "empenhado", "totalLiquidado": "liquidado"}[metric_a]
    label_b = {"totalPago": "pago", "totalEmpenhado": "empenhado", "totalLiquidado": "liquidado"}[metric_b]

    base = f"Qual a diferença entre o total {label_a} e o total {label_b} pela unidade orçamentária {entity_value_in_question}" if entity_kind == "orgao" else f"Qual a diferença entre o total {label_a} e o total {label_b} na função orçamentária {entity_value_in_question}"
    return f"{base} em {MONTH_NAME[int(month)]} de {year}?" if month is not None else f"{base} em {year}?"

def build_question_ratio(entity_kind: str, entity_value_in_question: str, year: int = 2025, month: Optional[int] = None) -> str:
    base = f"Qual o percentual de execução orçamentária (pago/empenhado) na função orçamentária {entity_value_in_question}" if entity_kind == "funcao" else f"Qual o percentual de execução orçamentária (pago/empenhado) pela unidade orçamentária {entity_value_in_question}"
    return f"{base} em {MONTH_NAME[int(month)]} de {year}?" if month is not None else f"{base} em {year}?"

def build_question_topn_sum(filter_kind: str, filter_value_in_question: str, group_kind: str, n: int = 3, year: int = 2025, month: Optional[int] = None) -> str:
    if filter_kind == "funcao" and group_kind == "natureza":
        base = f"Qual a soma das {n} maiores naturezas de despesa na função orçamentária {filter_value_in_question}"
    elif filter_kind == "paoe" and group_kind == "credor":
        base = f"Qual a soma dos {n} maiores credores no programa {filter_value_in_question}"
    else:
        base = f"Qual a soma dos {n} maiores itens em {filter_value_in_question}"

    return f"{base} em {MONTH_NAME[int(month)]} de {year}?" if month is not None else f"{base} em {year}?"

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Gera pool grande de gabarito (2025)")
    parser.add_argument("--csv", type=str, default="data/despesa_2025.csv", help="Caminho do CSV")
    parser.add_argument("--out_pool", type=str, default="training/gabarito_pool_2025.jsonl")
    parser.add_argument("--out_stats", type=str, default="training/gabarito_pool_2025_stats.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k_credores", type=int, default=1000)
    parser.add_argument("--top_k_paoe", type=int, default=500)
    parser.add_argument("--top_k_fontes", type=int, default=500)
    parser.add_argument("--top_k_naturezas", type=int, default=500)
    parser.add_argument("--months_per_entity", type=int, default=3)
    parser.add_argument("--typo_rate", type=float, default=0.20)
    parser.add_argument("--typo_entity_share", type=float, default=0.50)
    parser.add_argument("--ambiguous_total", type=int, default=200)
    parser.add_argument("--ambiguous_min_matches", type=int, default=2)
    parser.add_argument("--ambiguous_max_matches", type=int, default=7)
    
    # NOVOS ARGUMENTOS PARA LLM
    parser.add_argument("--usar_llm", action="store_true", help="Usa LLM para reescrever perguntas com linguagem natural real (Testa robustez do regex)")
    parser.add_argument("--llm_rate", type=float, default=0.5, help="Fração das perguntas que serão parafraseadas (0 a 1)")

    args = parser.parse_args()
    rng = random.Random(args.seed)

    t0 = time.time()
    df = carregar_dados(args.csv)
    df = ensure_time_cols(df)
    df = df[df["codExercicioNum"] == 2025].copy()

    for kind, col in ENTITY_COLS.items():
        if col in df.columns:
            df[col] = df[col].astype("string")

    def top_k(col: str, k: int) -> List[str]:
        if col not in df.columns: return []
        g = df.groupby(col, observed=True)["totalPago"].sum().sort_values(ascending=False)
        return [str(v) for v in g.index.tolist() if is_valid_entity(v)][:k]

    orgaos = [str(v) for v in df[ENTITY_COLS["orgao"]].dropna().unique().tolist() if is_valid_entity(v)] if ENTITY_COLS["orgao"] in df.columns else []
    funcoes = [str(v) for v in df[ENTITY_COLS["funcao"]].dropna().unique().tolist() if is_valid_entity(v)] if ENTITY_COLS["funcao"] in df.columns else []
    fontes = top_k(ENTITY_COLS["fonte"], args.top_k_fontes)
    naturezas = top_k(ENTITY_COLS["natureza"], args.top_k_naturezas)
    paoes = top_k(ENTITY_COLS["paoe"], args.top_k_paoe)
    credores = top_k(ENTITY_COLS["credor"], args.top_k_credores)

    print("Entidades carregadas.")
    os.makedirs(os.path.dirname(args.out_pool) or ".", exist_ok=True)

    items: List[Dict[str, Any]] = []
    next_id = 1
    llm_calls_made = 0

    def process_llm_paraphrase(pergunta: str, current_tags: List[str]) -> Tuple[str, List[str]]:
        nonlocal llm_calls_made
        if args.usar_llm and rng.random() < args.llm_rate:
            llm_calls_made += 1
            print(f"⏳ Processando LLM... {llm_calls_made} chamadas realizadas (Item atual: {next_id})", end="\r")
            
            p_nova = parafrasear_com_llm(pergunta)
            if p_nova != pergunta:
                return p_nova, [t for t in current_tags if t != "clean"] + ["llm_paraphrased"]
        return pergunta, current_tags

    def add_item(item: Dict[str, Any]):
        nonlocal next_id
        item["schema_version"] = SCHEMA_VERSION
        item["id"] = next_id
        next_id += 1
        items.append(item)
        
        if next_id % 100 == 0:
            with open(args.out_pool + ".backup", "w", encoding="utf-8") as f:
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # 1) NUMÉRICOS (single-turn)
    def gen_sum_items(entity_kind: str, entity_values: List[str], metric: str, nivel: str):
        col = ENTITY_COLS[entity_kind]
        for ev in entity_values:
            q_clean = build_question_sum(metric, entity_kind, ev, year=2025, month=None)
            val = compute_value_sum(df, metric, col, ev, year=2025, month=None)
            
            q_final, tags = process_llm_paraphrase(q_clean, ["numeric", "year", f"entity:{entity_kind}", "clean"])

            add_item({
                "nivel": nivel, "tipo": f"sum_{metric}_{entity_kind}_year", "tags": tags,
                "pergunta": q_final, "expected_outcome": "numeric", "resposta_esperada": float(val),
                "entity": make_entity_meta(col, ev, match="exact"),
                "auto_disambiguation": {
                    "strategy": "force_exact_match", "entity_col": col, "canonical_value": ev,
                    "rewrite_user_prompt": build_force_exact_prompt(q_final, col, ev, year=2025, month=None),
                },
                "expected_spec": make_expected_spec(intent="sum", metric=metric, year=2025, month=None, entity_col=col, entity_text=ev),
                "gabarito_method": {"filters": {"codExercicioNum": 2025, col: ev}, "aggregation": {"type": "sum", "metric": metric}, "entity_match": "exact"},
            })

            months = choose_months_for_entity(df, col, ev, metric, rng, args.months_per_entity)
            for m in months:
                q_m = build_question_sum(metric, entity_kind, ev, year=2025, month=m)
                val_m = compute_value_sum(df, metric, col, ev, year=2025, month=m)
                
                q_m_final, tags_m = process_llm_paraphrase(q_m, ["numeric", "month", f"entity:{entity_kind}", "clean"])

                add_item({
                    "nivel": nivel, "tipo": f"sum_{metric}_{entity_kind}_month", "tags": tags_m,
                    "pergunta": q_m_final, "expected_outcome": "numeric", "resposta_esperada": float(val_m),
                    "entity": make_entity_meta(col, ev, match="exact"),
                    "auto_disambiguation": {
                        "strategy": "force_exact_match", "entity_col": col, "canonical_value": ev,
                        "rewrite_user_prompt": build_force_exact_prompt(q_m_final, col, ev, year=2025, month=int(m)),
                    },
                    "expected_spec": make_expected_spec(intent="sum", metric=metric, year=2025, month=m, entity_col=col, entity_text=ev),
                    "gabarito_method": {"filters": {"codExercicioNum": 2025, "mesEmpenhoNum": int(m), col: ev}, "aggregation": {"type": "sum", "metric": metric}, "entity_match": "exact"},
                })

    gen_sum_items("orgao", orgaos, "totalPago", nivel="simples")
    gen_sum_items("orgao", orgaos, "totalEmpenhado", nivel="simples")
    gen_sum_items("orgao", orgaos, "totalLiquidado", nivel="simples")
    gen_sum_items("funcao", funcoes, "totalPago", nivel="agregacao")
    gen_sum_items("natureza", naturezas, "totalPago", nivel="agregacao")
    gen_sum_items("fonte", fontes, "totalPago", nivel="agregacao")
    gen_sum_items("paoe", paoes, "totalPago", nivel="agregacao")
    gen_sum_items("credor", credores, "totalPago", nivel="agregacao")

    def gen_diff_items(entity_kind: str, entity_values: List[str], metric_a: str, metric_b: str):
        col = ENTITY_COLS[entity_kind]
        for ev in entity_values:
            q = build_question_diff(entity_kind, ev, metric_a, metric_b, year=2025, month=None)
            val = compute_value_diff(df, col, ev, metric_a, metric_b, year=2025, month=None)
            q_final, tags = process_llm_paraphrase(q, ["numeric", "year", "diff", f"entity:{entity_kind}", "clean"])

            add_item({
                "nivel": "comparativo", "tipo": f"diff_{metric_a}_minus_{metric_b}_{entity_kind}_year", "tags": tags,
                "pergunta": q_final, "expected_outcome": "numeric", "resposta_esperada": float(val),
                "entity": make_entity_meta(col, ev, match="exact"),
                "auto_disambiguation": {
                    "strategy": "force_exact_match", "entity_col": col, "canonical_value": ev,
                    "rewrite_user_prompt": build_force_exact_prompt(q_final, col, ev, year=2025, month=None),
                },
                "expected_spec": make_expected_spec(intent="diff", metric=None, year=2025, month=None, entity_col=col, entity_text=ev, metric_a=metric_a, metric_b=metric_b),
                "gabarito_method": {"filters": {"codExercicioNum": 2025, col: ev}, "aggregation": {"type": "diff", "metric_a": metric_a, "metric_b": metric_b}, "entity_match": "exact"},
            })

    gen_diff_items("orgao", orgaos, "totalEmpenhado", "totalPago")
    gen_diff_items("funcao", funcoes, "totalLiquidado", "totalPago")

    def gen_ratio_items(entity_kind: str, entity_values: List[str]):
        col = ENTITY_COLS[entity_kind]
        for ev in entity_values:
            q = build_question_ratio(entity_kind, ev, year=2025, month=None)
            val = compute_value_ratio_pct(df, col, ev, "totalPago", "totalEmpenhado", year=2025, month=None)
            q_final, tags = process_llm_paraphrase(q, ["numeric", "year", "ratio", f"entity:{entity_kind}", "clean"])

            add_item({
                "nivel": "complexo", "tipo": f"ratio_pago_empenhado_{entity_kind}_year", "tags": tags,
                "pergunta": q_final, "expected_outcome": "numeric", "resposta_esperada": float(val),
                "entity": make_entity_meta(col, ev, match="exact"),
                "auto_disambiguation": {
                    "strategy": "force_exact_match", "entity_col": col, "canonical_value": ev,
                    "rewrite_user_prompt": build_force_exact_prompt(q_final, col, ev, year=2025, month=None),
                },
                "expected_spec": make_expected_spec(intent="ratio", metric=None, year=2025, month=None, entity_col=col, entity_text=ev, metric_num="totalPago", metric_den="totalEmpenhado"),
                "gabarito_method": {"filters": {"codExercicioNum": 2025, col: ev}, "aggregation": {"type": "ratio_pct", "num": "totalPago", "den": "totalEmpenhado"}, "entity_match": "exact"},
            })

    gen_ratio_items("funcao", funcoes)

    for func in funcoes:
        q = build_question_topn_sum("funcao", func, "natureza", n=3, year=2025, month=None)
        val = compute_topn_sum(df, ENTITY_COLS["funcao"], func, ENTITY_COLS["natureza"], "totalPago", 3, year=2025, month=None)
        q_final, tags = process_llm_paraphrase(q, ["numeric", "year", "topn_sum", "entity:funcao", "group:natureza", "clean"])

        add_item({
            "nivel": "complexo", "tipo": "top3_naturezas_por_funcao_year", "tags": tags,
            "pergunta": q_final, "expected_outcome": "numeric", "resposta_esperada": float(val),
            "entity": make_entity_meta(ENTITY_COLS["funcao"], func, match="exact"),
            "auto_disambiguation": {
                "strategy": "force_exact_match", "entity_col": ENTITY_COLS["funcao"], "canonical_value": func,
                "rewrite_user_prompt": build_force_exact_prompt(q_final, ENTITY_COLS["funcao"], func, year=2025, month=None),
            },
            "expected_spec": make_expected_spec(intent="topn_sum", metric="totalPago", year=2025, month=None, entity_col=ENTITY_COLS["funcao"], entity_text=func, group_col=ENTITY_COLS["natureza"], top_n=3),
            "gabarito_method": {"filters": {"codExercicioNum": 2025, ENTITY_COLS["funcao"]: func}, "aggregation": {"type": "topn_sum", "metric": "totalPago", "group_col": ENTITY_COLS["natureza"], "n": 3}, "entity_match": "exact"},
        })

    # 2) AMBÍGUOS (multi-turn) com DESAMBIGUAÇÃO AUTOMÁTICA
    ambiguous_generated = 0
    def gen_ambiguous_for_kind(entity_kind: str, values: List[str], metric: str = "totalPago", nivel: str = "complexo"):
        nonlocal ambiguous_generated
        if not values or ambiguous_generated >= args.ambiguous_total: return
        col = ENTITY_COLS[entity_kind]

        for canonical in values:
            if ambiguous_generated >= args.ambiguous_total: break
            tok = find_ambiguous_token_for_value(values=values, canonical=canonical, min_matches=args.ambiguous_min_matches, max_matches=args.ambiguous_max_matches)
            if not tok: continue
            matches = count_contains_matches(values, tok)
            if not (args.ambiguous_min_matches <= len(matches) <= args.ambiguous_max_matches): continue

            q1 = build_question_sum(metric, entity_kind, tok, year=2025, month=None)
            q1_final, tags = process_llm_paraphrase(q1, ["multi_turn", "ambiguous", "year", f"entity:{entity_kind}", "clean", "auto_disambiguation:force_exact"])
            
            q2 = build_force_exact_prompt(q1_final, col, canonical, year=2025, month=None)
            v_final = compute_value_sum(df, metric, col, canonical, year=2025, month=None)

            add_item({
                "nivel": nivel, "tipo": f"ambiguous_{entity_kind}_{metric}_year", "tags": tags,
                "expected_outcome": "multi_turn", "entity": make_entity_meta(col, canonical, match="exact"),
                "auto_disambiguation": {"strategy": "force_exact_match", "entity_col": col, "canonical_value": canonical, "rewrite_user_prompt": q2},
                "turns": [
                    {
                        "user": q1_final, "expected_outcome": "disambiguate",
                        "expected_spec": make_expected_spec(intent="sum", metric=metric, year=2025, month=None, entity_col=col, entity_text=tok),
                        "expected_ambiguity": {"entity_col": col, "contains_token": tok, "min_matches": args.ambiguous_min_matches, "max_matches": args.ambiguous_max_matches, "canonical_choice_text": canonical, "matches_count": int(len(matches)), "matches_preview": matches[:10]},
                    },
                    {
                        "user": q2, "expected_outcome": "numeric", "resposta_esperada": float(v_final),
                        "expected_spec": make_expected_spec(intent="sum", metric=metric, year=2025, month=None, entity_col=col, entity_text=canonical),
                        "spec_override": {"strategy": "force_exact_match", "entity_col": col, "canonical_value": canonical, "match": "exact"},
                    },
                ],
                "final_resposta_esperada": float(v_final),
                "gabarito_method": {"turn1": {"expect": "disambiguate", "entity_match": "contains->multiple"}, "turn2": {"filters": {"codExercicioNum": 2025, col: canonical}, "aggregation": {"type": "sum", "metric": metric}, "entity_match": "exact"}},
            })
            ambiguous_generated += 1

    if args.ambiguous_total > 0:
        gen_ambiguous_for_kind("orgao", orgaos, metric="totalPago", nivel="complexo")
        gen_ambiguous_for_kind("paoe", paoes, metric="totalPago", nivel="complexo")
        gen_ambiguous_for_kind("natureza", naturezas, metric="totalPago", nivel="complexo")

    # 3) Injeção de typos 
    print("\n✅ Construção via LLM finalizada. Injetando erros de digitação (typos)...")
    typo_rate = max(0.0, min(1.0, float(args.typo_rate)))
    if typo_rate > 0 and items:
        total_items = len(items)
        n_typo = int(round(total_items * typo_rate))
        n_typo_entity = int(round(n_typo * float(args.typo_entity_share)))
        n_typo_intent = n_typo - n_typo_entity

        idxs = list(range(total_items))
        rng.shuffle(idxs)
        idx_entity = set(idxs[:n_typo_entity])
        idx_intent = set(idxs[n_typo_entity:n_typo_entity + n_typo_intent])

        def mutate_single_turn_entity(it: Dict[str, Any], severity: str):
            spec = it.get("expected_spec") or {}
            ent_text = spec.get("entity_text")
            if not ent_text or not isinstance(ent_text, str): return False
            q = it.get("pergunta", "")
            if not q or ent_text not in q: return False
            ent_typo = apply_typo(ent_text, rng, severity)
            it["pergunta"] = q.replace(ent_text, ent_typo, 1)
            it["tags"] = [t for t in it.get("tags", []) if t != "clean"] + [f"typo_entity:{severity}"]
            return True

        def mutate_single_turn_intent(it: Dict[str, Any], severity: str):
            q = it.get("pergunta", "")
            if not q: return False
            q2, ok = typo_on_intent_word(q, rng, severity)
            if not ok: return False
            it["pergunta"] = q2
            it["tags"] = [t for t in it.get("tags", []) if t != "clean"] + [f"typo_intent:{severity}"]
            return True

        for i, it in enumerate(items):
            sev = sample_severity(rng)
            if i in idx_entity:
                if it.get("expected_outcome") != "multi_turn": mutate_single_turn_entity(it, sev)
            elif i in idx_intent:
                if it.get("expected_outcome") != "multi_turn": mutate_single_turn_intent(it, sev)

    # 4) VALIDAÇÃO DOS DADOS (Evita Falsos Negativos)
    print("\n🔍 Validando aderência estrita dos nomes ao dataset...")
    items, qtd_invalidos = validar_canonical_values(items, df)

    # Persistência em JSONL Final
    print("\n✅ Salvando arquivo final...")
    with open(args.out_pool, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            
    # Remove o arquivo de backup, pois o arquivo final e completo já foi salvo com sucesso
    if os.path.exists(args.out_pool + ".backup"):
        os.remove(args.out_pool + ".backup")

    counter_level = Counter(it.get("nivel") for it in items)
    counter_type = Counter(it.get("tipo") for it in items)
    counter_tags = Counter(t for it in items for t in it.get("tags", []))

    stats = {
        "schema_version": SCHEMA_VERSION, "csv": args.csv, "year": 2025,
        "rows": int(len(df)), "pool_items": int(len(items)), 
        "invalid_removed": qtd_invalidos, # Registro dos itens filtrados
        "levels": dict(counter_level),
        "top_types": dict(counter_type.most_common(25)), "top_tags": dict(counter_tags.most_common(50)),
        "args": vars(args), "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(args.out_stats) or ".", exist_ok=True)
    with open(args.out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n🎉 Gabarito gerado com sucesso!")
    print(f"  Itens totais válidos: {len(items)}")
    print(f"  Arquivo salvo em: {args.out_pool}")
    print(f"  Tempo total: {stats['elapsed_seconds']} segundos")

if __name__ == "__main__":
    main()