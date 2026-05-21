"""
SCRIPT 4 — Análise Estatística (robusto)

Uso:
  python avaliacao/analise_estatistica.py --input training/resultados_100.json
  python avaliacao/analise_estatistica.py --input training/resultados_300.json --out training/relatorio_estatistico_300.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# SciPy é opcional (mantém compatibilidade com seu script antigo)
try:
    from scipy import stats  # type: ignore
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


# ---------------------------
# Utils
# ---------------------------
def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm_text(s: Any) -> str:
    s = _strip_accents(str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def load_resultados(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    # aceita lista direta, ou dict com "items"
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        return obj["items"]
    raise ValueError("Formato inesperado: esperado lista ou dict com chave 'items'.")


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + (z * z) / n
    center = p + (z * z) / (2 * n)
    margin = z * math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))
    lo = (center - margin) / denom
    hi = (center + margin) / denom
    return lo, hi


_MENU_HINTS = [
    "responda apenas com o numero",
    "encontrei mais de uma opcao possivel",
    "encontrei mais de uma opção possível",
]
_RE_ENUM_LINE = re.compile(r"^\s*\d+\.\s+\S")


def detect_menu_desambiguacao(texto: Optional[str], details: Optional[dict] = None) -> bool:
    """
    Detecta resposta de desambiguação (menu).
    Faz isso de forma tolerante a acentos.
    Também considera evidência estruturada no details.evidence.entity_resolution.status == 'ambiguous'.
    """
    if isinstance(details, dict):
        ev = (details.get("evidence") or {}) if isinstance(details.get("evidence"), dict) else {}
        er = (ev.get("entity_resolution") or {}) if isinstance(ev.get("entity_resolution"), dict) else {}
        if er.get("status") == "ambiguous":
            return True

    if not isinstance(texto, str) or not texto.strip():
        return False

    tnorm = norm_text(texto)
    for h in _MENU_HINTS:
        if norm_text(h) in tnorm:
            return True

    # lista enumerada (mesmo que só tenha 1 item)
    lines = texto.splitlines()
    enum_cnt = sum(1 for ln in lines if _RE_ENUM_LINE.match(ln.strip()))
    if enum_cnt >= 1 and ("opcao" in tnorm or "numero" in tnorm):
        return True

    return False


def get_entity_resolution_fields(r: dict) -> Tuple[Optional[str], Optional[str], dict]:
    details = r.get("details")
    if not isinstance(details, dict):
        return None, None, {}
    ev = details.get("evidence")
    if not isinstance(ev, dict):
        return None, None, {}
    er = ev.get("entity_resolution")
    if not isinstance(er, dict):
        return None, None, {}
    return er.get("status"), er.get("method"), er


# ---------------------------
# Main analysis
# ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Análise estatística dos resultados da avaliação")
    ap.add_argument("--input", "-i", type=str, required=True, help="Arquivo resultados_XXX.json")
    ap.add_argument("--out", "-o", type=str, default="training/relatorio_estatistico.json", help="Saída do relatório (.json)")
    args = ap.parse_args()

    resultados = load_resultados(args.input)
    n = len(resultados)

    if n == 0:
        raise SystemExit("Arquivo sem itens.")

    acertos = sum(1 for r in resultados if bool(r.get("acertou")))
    erros_total = n - acertos
    ex_pct = acertos / n * 100.0
    ci_lo, ci_hi = wilson_ci(acertos, n)

    # breakdown por expected_outcome / nível / tipo
    by_expected = defaultdict(lambda: [0, 0])
    by_nivel = defaultdict(lambda: [0, 0])
    by_tipo = defaultdict(lambda: [0, 0])

    # entity resolution
    er_status_counter = Counter()
    er_method_counter = Counter()
    wrong_er_status_counter = Counter()

    # menus
    menus_total = 0
    menus_in_numeric = 0
    wrong_menus_in_numeric = 0

    # causas raiz
    wrong_ambiguous = 0
    wrong_not_found = 0

    # indicadores de bug do resolver
    ambiguous_total_matches_1 = 0
    ambiguous_bestscore_ge_09 = 0
    ambiguous_bestscore_eq_10 = 0

    # latência
    lat = []

    for r in resultados:
        acertou = bool(r.get("acertou"))
        expected = r.get("expected_outcome") or "numeric"
        nivel = r.get("nivel") or "(missing)"
        tipo = r.get("tipo") or "(missing)"

        by_expected[expected][1] += 1
        by_nivel[nivel][1] += 1
        by_tipo[tipo][1] += 1
        if acertou:
            by_expected[expected][0] += 1
            by_nivel[nivel][0] += 1
            by_tipo[tipo][0] += 1

        if isinstance(r.get("latencia_segundos"), (int, float)):
            lat.append(float(r["latencia_segundos"]))

        er_status, er_method, er = get_entity_resolution_fields(r)
        if er_status:
            er_status_counter[er_status] += 1
        if er_method:
            er_method_counter[er_method] += 1

        is_menu = detect_menu_desambiguacao(r.get("resposta_chatbot_texto"), r.get("details"))
        if is_menu:
            menus_total += 1
            if expected == "numeric":
                menus_in_numeric += 1
                if not acertou:
                    wrong_menus_in_numeric += 1

        if not acertou and er_status:
            wrong_er_status_counter[er_status] += 1
            if er_status == "ambiguous":
                wrong_ambiguous += 1
                tm = er.get("total_matches")
                bs = er.get("best_score")
                if tm == 1:
                    ambiguous_total_matches_1 += 1
                if isinstance(bs, (int, float)):
                    if bs >= 0.9:
                        ambiguous_bestscore_ge_09 += 1
                    if bs >= 1.0:
                        ambiguous_bestscore_eq_10 += 1
            elif er_status == "not_found":
                wrong_not_found += 1

    # imprimir resumo
    print("=" * 70)
    print("RELATÓRIO — ANÁLISE ESTATÍSTICA DA AVALIAÇÃO")
    print("=" * 70)
    print(f"Arquivo: {args.input}")
    print(f"Itens:   {n}")
    print()
    print("1) Execution Accuracy (EX)")
    print(f"   Acertos: {acertos}/{n} = {ex_pct:.1f}%")
    print(f"   IC 95% (Wilson): [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")
    print()
    print("2) Breakdown por expected_outcome")
    for k, (a, t) in sorted(by_expected.items(), key=lambda x: x[0]):
        pct = (a / t * 100.0) if t else 0.0
        print(f"   {k:>10}: {a}/{t} = {pct:.1f}%")
    print()
    print("3) Menus de desambiguação")
    print(f"   Menus (total): {menus_total}/{n}")
    print(f"   Menus em itens numeric: {menus_in_numeric}/{by_expected['numeric'][1] if 'numeric' in by_expected else 0}")
    print(f"   Menus (ERRADOS) em numeric: {wrong_menus_in_numeric}")
    print()
    print("4) Entity resolution (visão geral)")
    if er_status_counter:
        print("   status (todos os itens):")
        for st, c in er_status_counter.most_common():
            print(f"     {st}: {c}")
    if wrong_er_status_counter:
        print("   status (somente erros):")
        for st, c in wrong_er_status_counter.most_common():
            print(f"     {st}: {c}")
    print()
    print("5) Indicadores de bug/ajuste no resolver")
    print(f"   Erros por ambiguous: {wrong_ambiguous}")
    print(f"     ambiguous com total_matches==1: {ambiguous_total_matches_1}")
    print(f"     ambiguous com best_score>=0.9:  {ambiguous_bestscore_ge_09}")
    print(f"     ambiguous com best_score==1.0:  {ambiguous_bestscore_eq_10}")
    print(f"   Erros por not_found: {wrong_not_found}")
    print()
    print("6) Latência (segundos)")
    if lat:
        arr = np.array(lat, dtype=float)
        p95 = float(np.percentile(arr, 95))
        print(f"   média:   {float(arr.mean()):.3f}s")
        print(f"   mediana: {float(np.median(arr)):.3f}s")
        print(f"   p95:     {p95:.3f}s")
        print(f"   min/max: {float(arr.min()):.3f}s / {float(arr.max()):.3f}s")
    else:
        print("   (sem latências registradas)")

    # testes estatísticos (se SciPy disponível)
    teste_binomial = None
    qui2 = None
    kruskal = None
    spearman = None

    if SCIPY_OK:
        # Binomial: H0 acurácia <= 80%
        teste_binomial = float(stats.binomtest(acertos, n, p=0.80, alternative="greater").pvalue)

        # Qui-quadrado: acerto vs nível (se tiver >=2 níveis)
        niveis = sorted(by_nivel.keys())
        if len(niveis) >= 2:
            tabela = np.array([
                [by_nivel[nv][0] for nv in niveis],
                [by_nivel[nv][1] - by_nivel[nv][0] for nv in niveis],
            ])
            chi2, p_chi2, dof, _ = stats.chi2_contingency(tabela)
            qui2 = {"chi2": float(chi2), "p": float(p_chi2), "gl": int(dof), "niveis": niveis}

        # Kruskal-Wallis: latência por nível (se tiver pelo menos 2 grupos com dados)
        lat_by_level = []
        lat_levels = []
        for nv in sorted(by_nivel.keys()):
            vals = [float(r.get("latencia_segundos")) for r in resultados
                    if (r.get("nivel") == nv and isinstance(r.get("latencia_segundos"), (int, float)))]
            if len(vals) > 0:
                lat_by_level.append(vals)
                lat_levels.append(nv)
        if len(lat_by_level) >= 2:
            H, p_kw = stats.kruskal(*lat_by_level)
            kruskal = {"H": float(H), "p": float(p_kw), "niveis": lat_levels}

        # Spearman: complexidade vs latência
        nivel_num = {"simples": 1, "agregacao": 2, "comparativo": 3, "complexo": 4}
        xs = []
        ys = []
        for r in resultados:
            nv = r.get("nivel")
            lt = r.get("latencia_segundos")
            if nv in nivel_num and isinstance(lt, (int, float)):
                xs.append(nivel_num[nv])
                ys.append(float(lt))
        if len(xs) >= 3 and len(set(xs)) >= 2 and len(set(ys)) >= 2:
            rho, p_rho = stats.spearmanr(xs, ys)
            spearman = {"rho": float(rho), "p": float(p_rho)}

    # salvar relatório
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    relatorio = {
        "arquivo": args.input,
        "n_itens": int(n),
        "execution_accuracy_pct": round(float(ex_pct), 2),
        "acertos": int(acertos),
        "erros_total": int(erros_total),
        "ic_95_wilson_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "breakdown_expected_outcome": {
            k: {"acertos": int(v[0]), "total": int(v[1]), "pct": round(v[0] / v[1] * 100.0, 2) if v[1] else 0.0}
            for k, v in by_expected.items()
        },
        "breakdown_nivel": {
            k: {"acertos": int(v[0]), "total": int(v[1]), "pct": round(v[0] / v[1] * 100.0, 2) if v[1] else 0.0}
            for k, v in by_nivel.items()
        },
        "top_tipos_com_mais_erros": [
            {"tipo": k, "erros": int(by_tipo[k][1] - by_tipo[k][0])}
            for k, _ in Counter({t: (by_tipo[t][1] - by_tipo[t][0]) for t in by_tipo}).most_common(10)
        ],
        "menus_desambiguacao": {
            "menus_total": int(menus_total),
            "menus_in_numeric": int(menus_in_numeric),
            "wrong_menus_in_numeric": int(wrong_menus_in_numeric),
        },
        "entity_resolution": {
            "status_counts": dict(er_status_counter),
            "method_counts": dict(er_method_counter),
            "wrong_status_counts": dict(wrong_er_status_counter),
            "wrong_ambiguous": int(wrong_ambiguous),
            "wrong_not_found": int(wrong_not_found),
            "ambiguous_total_matches_1": int(ambiguous_total_matches_1),
            "ambiguous_bestscore_ge_09": int(ambiguous_bestscore_ge_09),
            "ambiguous_bestscore_eq_10": int(ambiguous_bestscore_eq_10),
        },
        "latencia": {
            "media": round(float(np.mean(lat)), 4) if lat else None,
            "mediana": round(float(np.median(lat)), 4) if lat else None,
            "p95": round(float(np.percentile(np.array(lat), 95)), 4) if lat else None,
            "min": round(float(min(lat)), 4) if lat else None,
            "max": round(float(max(lat)), 4) if lat else None,
        },
        "tests": {
            "scipy_available": bool(SCIPY_OK),
            "binomial_p_greater_080": round(teste_binomial, 6) if isinstance(teste_binomial, float) else None,
            "chi2_accuracy_by_level": qui2,
            "kruskal_latency_by_level": kruskal,
            "spearman_complexity_latency": spearman,
        },
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 70)
    print(f"Relatório salvo em: {args.out}")
    print("=" * 70)


if __name__ == "__main__":
    main()