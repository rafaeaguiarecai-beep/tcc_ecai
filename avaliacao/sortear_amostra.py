"""
SCRIPT 2 — Sorteio de Amostra (JSON ou JSONL)
- Lê um pool de gabarito (ex.: training/gabarito_pool_2025.jsonl ou .json)
- Sorteia amostra estratificada (agora: por expected_outcome e, opcionalmente, por nivel)
- Salva em training/amostra_<N>.json (por padrão)

Uso:
  python avaliacao/sortear_amostra.py --pool training/gabarito_pool_2025.jsonl --tamanho 200 --relatorio
  python avaliacao/sortear_amostra.py --pool training/gabarito_pool_2025.jsonl --percentual 10 --relatorio

Novidades:
- Estratificação por expected_outcome (ex.: "numeric" vs "multi_turn") para evitar sumir multi_turn
- Estratificação em 2 níveis: outcome -> nivel (proporcional ao pool)
- Seleção por índice (sem duplicatas e sem depender de igualdade de dict)
- Não modifica os itens originais do pool (copia antes de anexar ordem_execucao)
"""

import os
import json
import random
import argparse
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple


def _ler_pool(caminho_pool: str) -> List[dict]:
    if not os.path.exists(caminho_pool):
        raise FileNotFoundError(f"Pool não encontrado: {caminho_pool}")

    if caminho_pool.lower().endswith(".jsonl"):
        itens = []
        with open(caminho_pool, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception as e:
                    raise ValueError(f"JSON inválido em {caminho_pool} linha {ln}: {e}")
                if isinstance(obj, dict):
                    itens.append(obj)
        return itens

    # JSON normal (lista)
    with open(caminho_pool, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "items" in obj and isinstance(obj["items"], list):
        obj = obj["items"]

    if not isinstance(obj, list):
        raise ValueError(f"Esperava lista JSON em {caminho_pool}, mas veio: {type(obj)}")

    itens = [x for x in obj if isinstance(x, dict)]
    return itens


def _infer_expected_outcome(item: dict) -> str:
    """
    Normaliza/infere o expected_outcome para estratificação.
    """
    out = item.get("expected_outcome")
    if isinstance(out, str) and out.strip():
        return out.strip()

    # Heurística: se tem turns >= 2, é multi_turn
    turns = item.get("turns")
    if isinstance(turns, list) and len(turns) >= 2:
        return "multi_turn"

    # Se tem pergunta/resposta_esperada, é numeric
    if item.get("pergunta") is not None and item.get("resposta_esperada") is not None:
        return "numeric"

    return "unknown"


def _safe_int(x: Any) -> int:
    try:
        return int(x)
    except Exception:
        return 0


def _alocar_proporcional(total: int, counts: Dict[Any, int], rng: random.Random, ensure_min1: bool = False) -> Dict[Any, int]:
    """
    Aloca 'total' itens entre chaves proporcionalmente a counts[key],
    respeitando capacidade máxima counts[key].

    ensure_min1: tenta garantir ao menos 1 por chave (quando total >= nº de chaves),
    mas nunca ultrapassa capacidade.
    """
    keys = [k for k, c in counts.items() if c > 0]
    if total <= 0 or not keys:
        return {k: 0 for k in counts.keys()}

    # opcional: min 1 por chave
    alloc = {k: 0 for k in counts.keys()}
    if ensure_min1 and total >= len(keys):
        for k in keys:
            if counts[k] > 0:
                alloc[k] = 1
        total_remaining = total - sum(alloc.values())
    else:
        total_remaining = total

    # se já acabou
    if total_remaining <= 0:
        # ainda precisa respeitar capacidade (já respeita)
        return alloc

    # alocação base proporcional (maior resto)
    total_count = sum(counts[k] for k in keys)
    raw = {k: (counts[k] / total_count) * total_remaining for k in keys}
    base = {k: int(raw[k]) for k in keys}
    frac = {k: raw[k] - base[k] for k in keys}

    # aplica base com cap
    for k in keys:
        alloc[k] += min(base[k], max(0, counts[k] - alloc[k]))

    # distribui o resto (pelos maiores fracionários)
    used = sum(alloc.values())
    rem = total - used

    # ordenação determinística; desempate aleatório controlado (seed)
    tie = list(keys)
    rng.shuffle(tie)
    order = sorted(keys, key=lambda k: (frac.get(k, 0.0), counts[k], tie.index(k)), reverse=True)

    # primeiro passe: por maior resto, respeitando capacidade
    for k in order:
        if rem <= 0:
            break
        cap = counts[k] - alloc[k]
        if cap <= 0:
            continue
        add = min(cap, rem)
        alloc[k] += add
        rem -= add

    # se ainda faltar por causa de caps, completa por maior capacidade restante
    while rem > 0:
        candidates = [k for k in keys if alloc[k] < counts[k]]
        if not candidates:
            break
        candidates = sorted(candidates, key=lambda k: (counts[k] - alloc[k], counts[k]), reverse=True)
        for k in candidates:
            if rem <= 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                rem -= 1

    return alloc


def _sample_from_indices(rng: random.Random, indices: List[int], k: int) -> List[int]:
    if k <= 0:
        return []
    if k >= len(indices):
        return list(indices)
    return rng.sample(indices, k)


def sortear_amostra(
    caminho_pool: str,
    tamanho: int | None = None,
    percentual: float | None = None,
    seed: int = 42,
    estratificar_por_nivel: bool = True,
    estratificar_por_outcome: bool = True,
    ensure_min1_outcome: bool = True,
    relatorio: bool = False,
) -> List[dict]:
    rng = random.Random(seed)
    pool = _ler_pool(caminho_pool)

    total_disponivel = len(pool)
    if total_disponivel == 0:
        raise ValueError("Pool vazio. Nada para sortear.")

    if percentual is not None:
        if percentual <= 0:
            raise ValueError("--percentual deve ser > 0")
        tamanho_calc = int(total_disponivel * percentual / 100.0)
        tamanho = max(1, tamanho_calc)

    if tamanho is None:
        tamanho = 100

    if tamanho > total_disponivel:
        tamanho = total_disponivel

    # Pré-processa metadados por item (por índice)
    meta: Dict[int, Dict[str, Any]] = {}
    for i, item in enumerate(pool):
        outcome = _infer_expected_outcome(item)
        nivel = item.get("nivel", "desconhecido")
        meta[i] = {"outcome": outcome, "nivel": nivel}

    # Decide se realmente tem "nivel" no pool
    tem_nivel = estratificar_por_nivel and any(isinstance(pool[i].get("nivel", None), (str, int)) for i in range(len(pool)))

    # Agrupa por outcome (1º nível)
    if estratificar_por_outcome:
        groups_outcome: Dict[str, List[int]] = defaultdict(list)
        for i in range(len(pool)):
            groups_outcome[str(meta[i]["outcome"])].append(i)

        counts_outcome = {k: len(v) for k, v in groups_outcome.items()}
        alloc_outcome = _alocar_proporcional(
            total=tamanho,
            counts=counts_outcome,
            rng=rng,
            ensure_min1=ensure_min1_outcome,
        )

        selected_indices: List[int] = []

        # Para cada outcome, opcionalmente estratifica por nivel
        for outcome, idxs in groups_outcome.items():
            k_out = int(alloc_outcome.get(outcome, 0))
            if k_out <= 0:
                continue

            if not tem_nivel:
                selected_indices.extend(_sample_from_indices(rng, idxs, k_out))
                continue

            # 2º nível: nivel dentro do outcome
            groups_nivel: Dict[str, List[int]] = defaultdict(list)
            for i in idxs:
                groups_nivel[str(meta[i]["nivel"])].append(i)

            counts_nivel = {k: len(v) for k, v in groups_nivel.items()}
            alloc_nivel = _alocar_proporcional(
                total=k_out,
                counts=counts_nivel,
                rng=rng,
                ensure_min1=False,  # aqui pode explodir nº de grupos; melhor não forçar 1
            )

            for nivel, idxs_n in groups_nivel.items():
                k_n = int(alloc_nivel.get(nivel, 0))
                if k_n <= 0:
                    continue
                selected_indices.extend(_sample_from_indices(rng, idxs_n, k_n))

        # Pode haver leve diferença por caps/arredondamento; ajusta completando/trim
        # Remove duplicatas (não deveria acontecer com sample, mas garante)
        selected_set = list(dict.fromkeys(selected_indices))
        selected_indices = selected_set

        if len(selected_indices) < tamanho:
            faltam = tamanho - len(selected_indices)
            restantes = [i for i in range(len(pool)) if i not in set(selected_indices)]
            if restantes:
                selected_indices.extend(_sample_from_indices(rng, restantes, min(faltam, len(restantes))))

        if len(selected_indices) > tamanho:
            selected_indices = rng.sample(selected_indices, tamanho)

        rng.shuffle(selected_indices)

    else:
        # Sem estratificação por outcome: estratifica só por nivel (ou aleatório)
        indices = list(range(len(pool)))

        if not tem_nivel:
            selected_indices = _sample_from_indices(rng, indices, tamanho)
        else:
            groups = defaultdict(list)
            for i in indices:
                groups[str(meta[i]["nivel"])].append(i)

            counts = {k: len(v) for k, v in groups.items()}
            alloc = _alocar_proporcional(total=tamanho, counts=counts, rng=rng, ensure_min1=False)

            selected_indices = []
            for nivel, idxs in groups.items():
                k = int(alloc.get(nivel, 0))
                selected_indices.extend(_sample_from_indices(rng, idxs, k))

            # ajuste
            selected_indices = list(dict.fromkeys(selected_indices))
            if len(selected_indices) < tamanho:
                faltam = tamanho - len(selected_indices)
                restantes = [i for i in indices if i not in set(selected_indices)]
                selected_indices.extend(_sample_from_indices(rng, restantes, min(faltam, len(restantes))))
            if len(selected_indices) > tamanho:
                selected_indices = rng.sample(selected_indices, tamanho)
            rng.shuffle(selected_indices)

    # Gera amostra (cópias) + ordem_execucao
    amostra: List[dict] = []
    for ordem, idx in enumerate(selected_indices, 1):
        item = pool[idx]
        novo = dict(item)  # cópia rasa (suficiente para não poluir o pool com ordem_execucao)
        novo["ordem_execucao"] = ordem
        novo["pool_index"] = idx  # útil para debug/reprodutibilidade
        # garante outcome normalizado no item (ajuda estatística depois)
        if "expected_outcome" not in novo or not isinstance(novo.get("expected_outcome"), str):
            novo["expected_outcome"] = meta[idx]["outcome"]
        amostra.append(novo)

    if relatorio:
        c_out = Counter(_infer_expected_outcome(x) for x in amostra)
        c_niv = Counter(str(x.get("nivel", "desconhecido")) for x in amostra)
        print("📊 Relatório da amostra:")
        print(f"   Total: {len(amostra)}")
        print(f"   Outcomes: {dict(c_out)}")
        if tem_nivel:
            print(f"   Níveis:   {dict(c_niv)}")

    return amostra


def main():
    parser = argparse.ArgumentParser(description="Sorteia amostra do pool de gabarito (json/jsonl)")
    parser.add_argument("--pool", type=str, default=None, help="Caminho do pool (jsonl/json)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tamanho", type=int, help="Número absoluto de perguntas na amostra")
    group.add_argument("--percentual", type=float, help="Percentual do pool (ex: 10 para 10%)")
    parser.add_argument("--seed", type=int, default=42, help="Seed do sorteio")
    parser.add_argument("--saida", type=str, default=None, help="Arquivo de saída .json")

    parser.add_argument("--sem_estratificar_nivel", action="store_true", help="Desliga estratificação por nível")
    parser.add_argument("--sem_estratificar_outcome", action="store_true", help="Desliga estratificação por expected_outcome")
    parser.add_argument("--sem_min1_outcome", action="store_true", help="Não força min 1 por outcome (quando possível)")
    parser.add_argument("--relatorio", action="store_true", help="Imprime relatório de distribuição da amostra")

    args = parser.parse_args()

    # defaults inteligentes
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    training_dir = os.path.join(raiz, "training")
    os.makedirs(training_dir, exist_ok=True)

    if args.pool is None:
        pool_default_jsonl = os.path.join(training_dir, "gabarito_pool_2025.jsonl")
        pool_default_json = os.path.join(training_dir, "gabarito_1000.json")
        args.pool = pool_default_jsonl if os.path.exists(pool_default_jsonl) else pool_default_json

    amostra = sortear_amostra(
        caminho_pool=args.pool,
        tamanho=args.tamanho,
        percentual=args.percentual,
        seed=args.seed,
        estratificar_por_nivel=not args.sem_estratificar_nivel,
        estratificar_por_outcome=not args.sem_estratificar_outcome,
        ensure_min1_outcome=not args.sem_min1_outcome,
        relatorio=args.relatorio,
    )

    n = len(amostra)
    if args.saida is None:
        args.saida = os.path.join(training_dir, f"amostra_{n}.json")

    with open(args.saida, "w", encoding="utf-8") as f:
        json.dump(amostra, f, ensure_ascii=False, indent=2)

    print(f"✅ Amostra gerada: {n} itens")
    print(f"📁 Pool:  {args.pool}")
    print(f"📁 Saída: {args.saida}")


if __name__ == "__main__":
    main()