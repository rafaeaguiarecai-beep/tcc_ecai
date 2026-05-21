import os
import sys
import json
import time
import re
import argparse
import inspect
import traceback
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

# garante imports do projeto
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from etl import carregar_dados
from chatbot import perguntar  # obrigatório

# imports opcionais (como no app.py)
try:
    from chatbot import carregar_exemplos, carregar_golden_dataset
except Exception:
    carregar_exemplos = None
    carregar_golden_dataset = None

from avaliacao.sortear_amostra import sortear_amostra


# -----------------------------------------------------------------------------
# Helpers (iguais ao app.py)
# -----------------------------------------------------------------------------
def _safe_json_loads(s: str) -> Optional[dict]:
    try:
        return json.loads(s)
    except Exception:
        return None


def _normalize_chatbot_result(result: Any) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
    """
    Normaliza diferentes formatos para:
      - resposta_texto (str)
      - details (dict | None)  -> debug JSON parseado
      - artefato (str | None)  -> debug JSON string
    """
    if isinstance(result, str):
        return result, None, None

    if isinstance(result, tuple) and len(result) == 2:
        resposta, artefato = result
        details = None
        if isinstance(artefato, str):
            maybe = _safe_json_loads(artefato)
            if isinstance(maybe, dict):
                details = maybe
        return str(resposta), details, str(artefato)

    if isinstance(result, dict):
        resposta = result.get("answer") or result.get("resposta") or result.get("output") or str(result)
        details = result.get("debug") or result.get("details")
        artefato = result.get("code") or result.get("codigo") or result.get("spec") or result.get("queryspec")
        if details is None and isinstance(artefato, str):
            maybe = _safe_json_loads(artefato)
            if isinstance(maybe, dict):
                details = maybe
        return str(resposta), details if isinstance(details, dict) else None, str(artefato) if artefato is not None else None

    return str(result), None, None


def _extract_disambiguation(details: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Retorna dict com {spec, matches_display, top_cols} se a última resposta foi desambiguação.
    """
    if not isinstance(details, dict):
        return None

    ok = details.get("ok")
    evidence = details.get("evidence") or {}
    ent = evidence.get("entity_resolution") or {}

    total = ent.get("total_matches") or 0
    matches_display = ent.get("matches_display") or []
    top_cols = ent.get("top_cols") or []

    if (ok is False) and isinstance(total, int) and total > 1 and isinstance(matches_display, list) and len(matches_display) > 0:
        return {
            "spec": details.get("spec") or (evidence.get("spec") if isinstance(evidence.get("spec"), dict) else None),
            "matches_display": matches_display,
            "top_cols": top_cols,
            "entity_col": ent.get("entity_col") # Backup do comportamento antigo
        }

    return None


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _norm_text(s: str) -> str:
    s = _strip_accents(str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _find_choice_index_normalized(choices: List[str], canonical_value: str) -> Optional[int]:
    can_n = _norm_text(canonical_value)
    for i, c in enumerate(choices):
        if _norm_text(c) == can_n:
            return i
    return None


def _perguntar_accepts_spec_override() -> bool:
    try:
        return "spec_override" in inspect.signature(perguntar).parameters
    except Exception:
        return False


def _call_perguntar(
    pergunta: str,
    df,
    exemplos: Optional[List[dict]],
    usar_agente_fallback: bool,
    spec_override: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
    """
    Chama perguntar() de forma compatível e SEMPRE pede retornar_codigo=True se suportado.
    """
    sig = inspect.signature(perguntar)
    params = sig.parameters
    kwargs = {}

    if "exemplos" in params:
        kwargs["exemplos"] = exemplos or []
    if "usar_agente_fallback" in params:
        kwargs["usar_agente_fallback"] = bool(usar_agente_fallback)
    if "retornar_codigo" in params:
        kwargs["retornar_codigo"] = True
    if "debug" in params:
        kwargs["debug"] = False
    if spec_override is not None and "spec_override" in params:
        kwargs["spec_override"] = spec_override

    raw = perguntar(pergunta, df, **kwargs)
    return _normalize_chatbot_result(raw)


# -----------------------------------------------------------------------------
# Parsing de números (mantido)
# -----------------------------------------------------------------------------
def extrair_numero_resposta(texto: str):
    if not texto:
        return None
    texto_norm = texto.replace("\n", " ").strip()

    padrao_brl = r"R\$\s*([\d\.]+,\d{2})"
    matches_brl = re.findall(padrao_brl, texto_norm)
    if matches_brl:
        ultimo = matches_brl[-1].replace(".", "").replace(",", ".")
        try:
            return float(ultimo)
        except Exception:
            pass

    padrao_pct = r"([\d]+[,\.][\d]+)\s*%"
    matches_pct = re.findall(padrao_pct, texto_norm)
    if matches_pct:
        try:
            return float(matches_pct[-1].replace(",", "."))
        except Exception:
            pass

    padrao_br = r"([\-]?[\d]{1,3}(?:\.[\d]{3})+,\d{2})"
    matches_br = re.findall(padrao_br, texto_norm)
    if matches_br:
        try:
            return float(matches_br[-1].replace(".", "").replace(",", "."))
        except Exception:
            pass

    padrao_dec = r"([\-]?\d+[,\.]\d+)"
    matches_dec = re.findall(padrao_dec, texto_norm)
    if matches_dec:
        try:
            return float(matches_dec[-1].replace(",", "."))
        except Exception:
            pass

    padrao_int = r"([\-]?\d+)"
    matches_int = re.findall(padrao_int, texto_norm)
    if matches_int:
        try:
            return float(matches_int[-1])
        except Exception:
            pass

    return None


def numeros_iguais(esperado: float, obtido, tolerancia: float):
    if obtido is None:
        return False
    try:
        obtido = float(obtido)
    except (ValueError, TypeError):
        return False

    if esperado == 0:
        return abs(obtido) < 0.01
    return abs(esperado - obtido) / max(1e-12, abs(esperado)) <= tolerancia


# -----------------------------------------------------------------------------
# Avaliação single-turn
# -----------------------------------------------------------------------------
def avaliar_item_numeric(item: dict, df, exemplos, tolerancia: float, usar_agente_fallback: bool) -> dict:
    pergunta_txt = item.get("pergunta")
    esperado = item.get("resposta_esperada")

    resultado = {
        "id": item.get("id"),
        "nivel": item.get("nivel"),
        "tipo": item.get("tipo"),
        "expected_outcome": item.get("expected_outcome", "numeric"),
        "pergunta": pergunta_txt,
        "resposta_esperada": float(esperado) if esperado is not None else None,
        "resposta_chatbot_numero": None,
        "resposta_chatbot_texto": "",
        "artefato": "",
        "details": None,
        "acertou": False,
        "erro_execucao": "",
        "latencia_segundos": None,
        "tolerancia_usada": float(tolerancia),
    }

    if pergunta_txt is None or esperado is None:
        resultado["erro_execucao"] = "item_invalid_missing_pergunta_or_resposta_esperada"
        return resultado

    inicio = time.time()
    try:
        resposta_texto, details, artefato = _call_perguntar(
            pergunta=pergunta_txt,
            df=df,
            exemplos=exemplos,
            usar_agente_fallback=usar_agente_fallback,
            spec_override=None,
        )
        lat = round(time.time() - inicio, 2)

        # se pediu desambiguação, não tente extrair número (evita ler "2" do menu)
        dis = _extract_disambiguation(details)
        if dis is not None:
            resultado.update({
                "resposta_chatbot_texto": resposta_texto,
                "artefato": artefato or "",
                "details": details,
                "acertou": False,
                "latencia_segundos": lat,
                "erro_execucao": "asked_for_disambiguation_in_single_turn_item",
            })
            return resultado

        obtido = extrair_numero_resposta(resposta_texto)
        ok = numeros_iguais(float(esperado), obtido, tolerancia)

        resultado.update({
            "resposta_chatbot_numero": obtido,
            "resposta_chatbot_texto": resposta_texto,
            "artefato": artefato or "",
            "details": details,
            "acertou": bool(ok),
            "latencia_segundos": lat,
        })
        return resultado

    except Exception as e:
        lat = round(time.time() - inicio, 2)
        resultado["latencia_segundos"] = lat
        resultado["erro_execucao"] = f"{type(e).__name__}: {e}"
        resultado["artefato"] = traceback.format_exc()
        return resultado


# -----------------------------------------------------------------------------
# Avaliação multi-turn por menu + spec_override (conceito novo e robusto)
# -----------------------------------------------------------------------------
def _get_canonical_value(item: dict) -> str:
    auto = item.get("auto_disambiguation") or {}
    ent = item.get("entity") or {}
    v = auto.get("canonical_value") or ent.get("canonical_value") or ""
    return str(v)


def avaliar_item_multiturn(
    item: dict,
    df,
    exemplos,
    tolerancia: float,
    usar_agente_fallback: bool,
    modo_multiturn: str = "strict",  # strict ou lenient
    recall_k: int = 5,
) -> dict:
    turns = item.get("turns") if isinstance(item, dict) else None

    # esperado final
    esperado_final = None
    try:
        if isinstance(turns, list) and len(turns) >= 2 and isinstance(turns[1], dict) and turns[1].get("resposta_esperada") is not None:
            esperado_final = float(turns[1]["resposta_esperada"])
        elif item.get("final_resposta_esperada") is not None:
            esperado_final = float(item["final_resposta_esperada"])
    except Exception:
        esperado_final = None

    resultado = {
        "id": item.get("id"),
        "nivel": item.get("nivel"),
        "tipo": item.get("tipo"),
        "expected_outcome": "multi_turn",
        "modo_multiturn": modo_multiturn,
        "pergunta": None,
        "canonical_value": _get_canonical_value(item),
        "resposta_esperada": esperado_final,
        "resposta_chatbot_numero": None,     # número final
        "resposta_chatbot_texto": "",        # texto final
        "artefato": "",                      # artefato final
        "details": None,                     # details final
        "acertou": False,
        "erro_execucao": "",
        "latencia_segundos": None,
        "tolerancia_usada": float(tolerancia),

        # métricas de menu
        "menu_total_options": None,
        "menu_found_canonical": None,
        "menu_rank_1based": None,
        "menu_recall_at_k": None,

        # auditoria dos turnos
        "turns_execucao": [],
    }

    if not isinstance(turns, list) or len(turns) < 2:
        resultado["erro_execucao"] = "multiturn_invalid_missing_turns"
        return resultado
    if esperado_final is None:
        resultado["erro_execucao"] = "multiturn_invalid_missing_expected_final"
        return resultado

    q1 = turns[0].get("user") if isinstance(turns[0], dict) else None
    if not isinstance(q1, str) or not q1.strip():
        resultado["erro_execucao"] = "multiturn_invalid_turn1_user"
        return resultado

    resultado["pergunta"] = q1
    canonical = resultado["canonical_value"]

    accepts_spec_override = _perguntar_accepts_spec_override()
    lat_total = 0.0
    
    # Variáveis vitais para passar o contexto da coluna para o Turno 2
    escolhido_texto = None
    escolhido_coluna = None
    spec_from_t1 = None

    # ---------------- Turno 1 ----------------
    try:
        t1 = time.time()
        r1_txt, r1_details, r1_art = _call_perguntar(
            pergunta=q1,
            df=df,
            exemplos=exemplos,
            usar_agente_fallback=usar_agente_fallback,
            spec_override=None,
        )
        lat1 = round(time.time() - t1, 2)
        lat_total += lat1

        dis = _extract_disambiguation(r1_details)

        resultado["turns_execucao"].append({
            "turn": 1,
            "user": q1,
            "assistant_text": r1_txt,
            "artefato": r1_art,
            "details": r1_details,
            "latencia_segundos": lat1,
            "is_disambiguation_by_debug": bool(dis is not None),
        })

        # Se NÃO foi desambiguação:
        if dis is None:
            # lenient: se já respondeu número correto, aceita
            r1_num = extrair_numero_resposta(r1_txt)
            if modo_multiturn == "lenient" and r1_num is not None and numeros_iguais(esperado_final, r1_num, tolerancia):
                resultado.update({
                    "resposta_chatbot_numero": float(r1_num),
                    "resposta_chatbot_texto": r1_txt,
                    "artefato": r1_art or "",
                    "details": r1_details,
                    "acertou": True,
                    "latencia_segundos": round(lat_total, 2),
                    "erro_execucao": "",
                })
                return resultado

            # strict: falha porque esperávamos um menu
            resultado.update({
                "resposta_chatbot_numero": r1_num,
                "resposta_chatbot_texto": r1_txt,
                "artefato": r1_art or "",
                "details": r1_details,
                "acertou": False,
                "latencia_segundos": round(lat_total, 2),
                "erro_execucao": "multiturn_expected_disambiguation_but_not_triggered",
            })
            return resultado

        # Foi desambiguação: extrair menu, rank e colunas
        choices = dis.get("matches_display") or []
        spec_from_t1 = dis.get("spec") or {}
        top_cols = dis.get("top_cols") or []

        resultado["menu_total_options"] = int(len(choices))
        idx0 = _find_choice_index_normalized(choices, canonical_value=canonical)

        if idx0 is None:
            resultado.update({
                "menu_found_canonical": False,
                "menu_rank_1based": None,
                "menu_recall_at_k": False,
                "acertou": False,
                "latencia_segundos": round(lat_total, 2),
                "erro_execucao": "canonical_not_in_menu_choices",
            })
            return resultado

        rank1 = int(idx0 + 1)
        resultado["menu_found_canonical"] = True
        resultado["menu_rank_1based"] = rank1
        resultado["menu_recall_at_k"] = bool(rank1 <= int(recall_k))

        # -------------------------------------------------------------------
        # IMPLEMENTAÇÃO DA MELHORIA: Rastreio dinâmico da coluna do candidato
        # -------------------------------------------------------------------
        escolhido_texto = choices[idx0]
        
        if top_cols and idx0 < len(top_cols):
            escolhido_coluna = top_cols[idx0]
        else:
            escolhido_coluna = dis.get("entity_col") # Fallback se falhar

    except Exception as e:
        resultado["erro_execucao"] = f"turn1_{type(e).__name__}: {e}"
        resultado["artefato"] = traceback.format_exc()
        resultado["latencia_segundos"] = round(lat_total, 2)
        return resultado

    # ---------------- Turno 2 (reaplica q1 com spec_override ajustado) ----------------
    if not accepts_spec_override:
        resultado.update({
            "acertou": False,
            "erro_execucao": "chatbot_perguntar_no_spec_override_parameter",
            "latencia_segundos": round(lat_total, 2),
        })
        return resultado

    try:
        spec_override = dict(spec_from_t1) if isinstance(spec_from_t1, dict) else {}
        spec_override["entity_text"] = escolhido_texto
        if escolhido_coluna:
            spec_override["entity_col"] = escolhido_coluna # Força a coluna correta rastreada no menu!
        spec_override["force_exact_match"] = True

        t2 = time.time()
        r2_txt, r2_details, r2_art = _call_perguntar(
            pergunta=q1,
            df=df,
            exemplos=exemplos,
            usar_agente_fallback=usar_agente_fallback,
            spec_override=spec_override,
        )
        lat2 = round(time.time() - t2, 2)
        lat_total += lat2

        r2_num = extrair_numero_resposta(r2_txt)
        ok2 = numeros_iguais(esperado_final, r2_num, tolerancia)

        resultado["turns_execucao"].append({
            "turn": 2,
            "user": q1,
            "assistant_text": r2_txt,
            "assistant_num": r2_num,
            "artefato": r2_art,
            "details": r2_details,
            "latencia_segundos": lat2,
            "spec_override_used": spec_override,
        })

        resultado.update({
            "resposta_chatbot_numero": r2_num,
            "resposta_chatbot_texto": r2_txt,
            "artefato": r2_art or "",
            "details": r2_details,
            "acertou": bool(ok2),
            "latencia_segundos": round(lat_total, 2),
        })
        return resultado

    except Exception as e:
        resultado["erro_execucao"] = f"turn2_{type(e).__name__}: {e}"
        resultado["artefato"] = traceback.format_exc()
        resultado["latencia_segundos"] = round(lat_total, 2)
        return resultado


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Executa avaliação (sorteia amostra do pool e avalia)")
    parser.add_argument("--csv", type=str, default="data/despesa_2025.csv")
    parser.add_argument("--pool", type=str, default=None)
    parser.add_argument("--amostra", type=str, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tamanho", type=int)
    group.add_argument("--percentual", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerancia", type=float, default=0.01)
    parser.add_argument("--sem_agente", action="store_true")
    parser.add_argument("--salvar_amostra", action="store_true")
    parser.add_argument("--saida_resultados", type=str, default=None)
    parser.add_argument("--modo_multiturn", type=str, default="strict", choices=["strict", "lenient"])
    parser.add_argument("--recall_k", type=int, default=5)
    args = parser.parse_args()

    training_dir = os.path.join(RAIZ, "training")
    os.makedirs(training_dir, exist_ok=True)

    if args.pool is None:
        pool_default_jsonl = os.path.join(training_dir, "gabarito_pool_2025.jsonl")
        pool_default_json = os.path.join(training_dir, "gabarito_1000.json")
        args.pool = pool_default_jsonl if os.path.exists(pool_default_jsonl) else pool_default_json

    df = carregar_dados(args.csv)

    exemplos = []
    if callable(carregar_exemplos):
        exemplos += (carregar_exemplos() or [])
    if callable(carregar_golden_dataset):
        exemplos += (carregar_golden_dataset() or [])

    # amostra
    if args.amostra:
        with open(args.amostra, "r", encoding="utf-8") as f:
            amostra = json.load(f)
        amostra_path = args.amostra
    else:
        amostra = sortear_amostra(
            caminho_pool=args.pool,
            tamanho=args.tamanho,
            percentual=args.percentual,
            seed=args.seed,
            estratificar_por_nivel=True,
        )
        n = len(amostra)
        amostra_path = os.path.join(training_dir, f"amostra_{n}.json")
        if args.salvar_amostra:
            with open(amostra_path, "w", encoding="utf-8") as f:
                json.dump(amostra, f, ensure_ascii=False, indent=2)

    n = len(amostra)
    if args.saida_resultados is None:
        args.saida_resultados = os.path.join(training_dir, f"resultados_{n}.json")

    print("=" * 70)
    print("AVALIAÇÃO AUTOMÁTICA DO CHATBOT")
    print(f"CSV: {args.csv}")
    print(f"POOL: {args.pool}")
    print(f"AMOSTRA: {amostra_path} ({n})")
    print(f"SAÍDA: {args.saida_resultados}")
    print(f"MODO multi_turn: {args.modo_multiturn}")
    print(f"spec_override suportado? {_perguntar_accepts_spec_override()}")
    print("=" * 70)

    tolerancia = float(args.tolerancia)
    usar_agente_fallback = not args.sem_agente

    resultados = []
    acertos = 0

    for i, item in enumerate(amostra, 1):
        if not isinstance(item, dict):
            continue

        expected_outcome = item.get("expected_outcome")
        if expected_outcome is None and item.get("pergunta") is not None:
            expected_outcome = "numeric"

        if expected_outcome == "multi_turn":
            res = avaliar_item_multiturn(
                item=item,
                df=df,
                exemplos=exemplos,
                tolerancia=tolerancia,
                usar_agente_fallback=usar_agente_fallback,
                modo_multiturn=args.modo_multiturn,
                recall_k=int(args.recall_k),
            )
        else:
            res = avaliar_item_numeric(
                item=item,
                df=df,
                exemplos=exemplos,
                tolerancia=tolerancia,
                usar_agente_fallback=usar_agente_fallback,
            )

        if res.get("acertou"):
            acertos += 1

        resultados.append(res)

        if i % 50 == 0:
            with open(args.saida_resultados, "w", encoding="utf-8") as f:
                json.dump(resultados, f, ensure_ascii=False, indent=2)
            print(f"checkpoint salvo ({i}/{n})")

    with open(args.saida_resultados, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    total_validos = len(resultados)
    taxa = (acertos / total_validos * 100.0) if total_validos else 0.0

    print("\n" + "=" * 70)
    print(f"Avaliação concluída: {acertos}/{total_validos} = {taxa:.1f}%")
    print(f"Resultados: {args.saida_resultados}")
    print("=" * 70)


if __name__ == "__main__":
    main()