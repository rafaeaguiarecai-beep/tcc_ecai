"""
_etl_.py — Pipeline de carga e preparação dos dados de despesa (CSV 2025).
"""

import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _norm_text(s: Any) -> str:
    s = _strip_accents(str(s)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


_MESES_MAP = {
    "jan": 1, "janeiro": 1, "fev": 2, "fevereiro": 2,
    "mar": 3, "marco": 3, "março": 3, "abr": 4, "abril": 4,
    "mai": 5, "maio": 5, "jun": 6, "junho": 6,
    "jul": 7, "julho": 7, "ago": 8, "agosto": 8,
    "set": 9, "setembro": 9, "out": 10, "outubro": 10,
    "nov": 11, "novembro": 11, "dez": 12, "dezembro": 12,
}


def _parse_mes_emp(x: Any) -> Optional[int]:
    if x is None or x is pd.NA:
        return None
    try:
        if isinstance(x, (int, np.integer)):
            v = int(x)
            return v if 1 <= v <= 12 else None
        if isinstance(x, (float, np.floating)) and not np.isnan(x):
            v = int(x)
            return v if 1 <= v <= 12 else None
    except Exception:
        pass
    txt = _norm_text(x)
    if not txt:
        return None
    if re.fullmatch(r"\d{1,2}", txt):
        v = int(txt)
        return v if 1 <= v <= 12 else None
    for k, v in _MESES_MAP.items():
        if re.search(rf"\b{k}\b", txt):
            return v
    return None


_RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2}|21\d{2})\b")


def _parse_year(x: Any) -> Optional[int]:
    if x is None or x is pd.NA:
        return None
    try:
        if isinstance(x, (int, np.integer)):
            y = int(x)
            return y if 1900 <= y <= 2100 else None
        if isinstance(x, (float, np.floating)) and not np.isnan(x):
            y = int(x)
            return y if 1900 <= y <= 2100 else None
    except Exception:
        pass
    txt = _norm_text(x)
    if not txt:
        return None
    m = _RE_YEAR.search(txt)
    if not m:
        return None
    y = int(m.group(1))
    return y if 1900 <= y <= 2100 else None


def _sanitize_int_range(series: pd.Series, lo: int, hi: int) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    s = s.where((s >= lo) & (s <= hi))
    return s.astype("Int64")


def _parse_number_series(series: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    raw = series.astype("string")

    def parse_one(val: Any) -> Optional[float]:
        if val is None or val is pd.NA:
            return None
        t = str(val).strip()
        if t == "" or t.lower() == "nan":
            return None
        t = re.sub(r"[Rr]\$\s*", "", t).replace("\u00a0", "").replace(" ", "")
        try:
            return float(t)
        except Exception:
            pass
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})*(,\d+)?", t):
            try:
                return float(t.replace(".", "").replace(",", "."))
            except Exception:
                return None
        if re.fullmatch(r"-?\d{1,3}(,\d{3})*(\.\d+)?", t):
            try:
                return float(t.replace(",", ""))
            except Exception:
                return None
        if re.fullmatch(r"-?\d+(,\d+)?", t):
            try:
                return float(t.replace(",", "."))
            except Exception:
                return None
        t2 = re.sub(r"[^0-9,.\-]", "", t)
        last_comma = t2.rfind(",")
        last_dot = t2.rfind(".")
        try:
            if last_comma > last_dot:
                return float(t2.replace(".", "").replace(",", "."))
            if last_dot > last_comma:
                return float(t2.replace(",", ""))
            return float(t2)
        except (ValueError, TypeError):
            return None

    parsed = raw.map(parse_one)
    parsed = pd.to_numeric(parsed, errors="coerce")
    stats = {
        "non_null_before": int(raw.notna().sum()),
        "parsed_non_null": int(parsed.notna().sum()),
        "failed": int(raw.notna().sum() - parsed.notna().sum()),
    }
    return parsed, stats


def _build_entity_index(df: pd.DataFrame, cols: List[str]) -> Dict[str, Dict[str, Any]]:
    idx: Dict[str, Dict[str, Any]] = {}
    for col in cols:
        if col not in df.columns:
            continue
        ser = df[col].astype("string").dropna()
        ser = ser[ser.str.strip() != ""]
        ser = ser[ser.str.lower() != "nan"]
        if ser.empty:
            continue
        vc = ser.value_counts(dropna=True)
        values = vc.index.tolist()
        counts = vc.values.tolist()
        norms = [_norm_text(v) for v in values]
        norm_seen: Dict[str, int] = {}
        final_values, final_norms, final_counts = [], [], []
        for i, n in enumerate(norms):
            if n not in norm_seen:
                norm_seen[n] = len(final_values)
                final_values.append(values[i])
                final_norms.append(n)
                final_counts.append(int(counts[i]))
            else:
                existing_idx = norm_seen[n]
                final_counts[existing_idx] += int(counts[i])
        idx[col] = {
            "values": final_values,
            "norms": final_norms,
            "counts": final_counts,
        }
    return idx


def _resolve_alias_to_real_value(canonical: str, values: List[str]) -> Optional[str]:
    if canonical in values:
        return canonical
    canonical_norm = _norm_text(canonical)
    for v in values:
        if _norm_text(v) == canonical_norm:
            return v
    # Token overlap: todos os tokens significativos do canonical presentes no valor
    canonical_tokens = set(re.findall(r"[a-z0-9]{3,}", canonical_norm))
    if canonical_tokens:
        for v in values:
            v_norm = _norm_text(v)
            v_tokens = set(re.findall(r"[a-z0-9]{3,}", v_norm))
            if canonical_tokens.issubset(v_tokens):
                return v
    # Containment
    for v in values:
        v_norm = _norm_text(v)
        if canonical_norm in v_norm or v_norm in canonical_norm:
            return v
    # Fuzzy: sigla presente no valor
    if len(canonical_norm) <= 10:
        for v in values:
            v_norm = _norm_text(v)
            if canonical_norm in v_norm:
                return v
    return None


def _build_auto_aliases(df: pd.DataFrame, colunas: List[str]) -> Dict[str, Dict[str, str]]:
    auto_aliases: Dict[str, Dict[str, str]] = {}
    for col in colunas:
        if col not in df.columns:
            continue
        col_aliases: Dict[str, str] = {}
        values = df[col].astype("string").dropna().unique().tolist()
        values = [str(v).strip() for v in values if str(v).strip() and str(v).lower() != "nan"]
        for v_str in values:
            m1 = re.search(r"[-–]\s*([A-Z]{2,10}(?:/[A-Z]{2,5})?)\s*$", v_str)
            if m1:
                sigla = m1.group(1).lower()
                real = _resolve_alias_to_real_value(v_str, values)
                if real:
                    col_aliases[sigla] = real
            m2 = re.search(r"\(([A-Z]{2,10}(?:/[A-Z]{2,5})?)\)", v_str)
            if m2:
                sigla = m2.group(1).lower()
                real = _resolve_alias_to_real_value(v_str, values)
                if real:
                    col_aliases[sigla] = real
        if col_aliases:
            auto_aliases[col] = col_aliases
    return auto_aliases


def _build_validated_aliases(
    df: pd.DataFrame,
    auto_aliases: Dict[str, Dict[str, str]],
    manual_aliases: Dict[str, Dict[str, str]],
) -> Dict[str, Dict[str, str]]:
    merged: Dict[str, Dict[str, str]] = {}
    todas_cols = set(list(auto_aliases.keys()) + list(manual_aliases.keys()))
    for col in todas_cols:
        combined = {**auto_aliases.get(col, {}), **manual_aliases.get(col, {})}
        if col not in df.columns:
            merged[col] = combined
            continue
        values = df[col].astype("string").dropna().unique().tolist()
        values = [str(v).strip() for v in values if str(v).strip() and str(v).lower() != "nan"]
        validated: Dict[str, str] = {}
        for alias_key, canonical in combined.items():
            real = _resolve_alias_to_real_value(canonical, values)
            if real is not None:
                validated[alias_key] = real
        merged[col] = validated
    return merged


def _build_natureza_aliases(df: pd.DataFrame) -> Dict[str, str]:
    col = "dsNaturezaDespesa"
    if col not in df.columns:
        return {}
    values = df[col].astype("string").dropna().unique().tolist()
    values = [str(v).strip() for v in values if str(v).strip() and str(v).lower() != "nan"]
    aliases: Dict[str, str] = {}
    for v in values:
        n = _norm_text(v)
        if n:
            aliases[n] = v
    token_targets: Dict[str, set] = {}
    stopwords = {"civil", "militar", "pessoa", "juridica", "fisica", "outros", "outras"}
    for v in values:
        toks = set(re.findall(r"[a-z]{5,}", _norm_text(v))) - stopwords
        for tok in toks:
            token_targets.setdefault(tok, set()).add(v)
    for tok, targets in token_targets.items():
        if len(targets) == 1:
            aliases[tok] = next(iter(targets))
    return aliases


def diagnosticar_entidade(df: pd.DataFrame, termo: str, cols: Optional[List[str]] = None) -> None:
    if cols is None:
        cols = [
            "descUnidadeOrcamentaria", "descricaoFuncao", "fonteRecurso",
            "dsNaturezaDespesa", "paoe", "razaoSocialCredor",
        ]
    print(f"\n🔍 Diagnóstico para termo: '{termo}'")
    print("=" * 60)
    encontrou = False
    for col in cols:
        if col not in df.columns:
            continue
        matches = (
            df[col].astype("string").dropna()
            .pipe(lambda s: s[s.str.contains(termo, case=False, na=False)])
            .unique()
        )
        if len(matches) > 0:
            encontrou = True
            print(f"\n[{col}]")
            for m in matches:
                print(f"  repr : {repr(m)}")
                print(f"  norm : {repr(_norm_text(m))}")
    if not encontrou:
        print(f"  ❌ Nenhum valor contendo '{termo}' encontrado.")
    print("=" * 60)


def carregar_dados(caminho: Optional[str] = None) -> pd.DataFrame:
    if caminho is None:
        caminho = "despesa_2025.csv" if os.path.exists("despesa_2025.csv") else "data/despesa_2025.csv"
    if not os.path.exists(caminho):
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    print(f"📂 Carregando dados de: {caminho}")
    inicio = time.time()

    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(caminho, sep=",", encoding=enc, on_bad_lines="skip",
                             quotechar='"', low_memory=False)
            break
        except Exception:
            continue
    else:
        raise RuntimeError(f"Não foi possível ler o CSV: {caminho}")

    df.columns = df.columns.str.strip()

    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip()

    for id_col in ["cpfCnpjCredor", "cnpjCpfCredor", "cpfCnpj", "cnpjCpf",
                    "codigoFuncao", "codUnidadeOrcamentaria", "codigoPaoe",
                    "codigoFonteRecurso", "codigoNaturezaDespesa"]:
        if id_col in df.columns:
            df[id_col] = df[id_col].astype("string").str.strip()

    money_cols = [c for c in df.columns
                  if c.lower().startswith("total") or c.lower().startswith("valor") or c.lower().startswith("vl")]
    parse_report: Dict[str, Dict[str, int]] = {}
    for col in money_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            n = int(df[col].notna().sum())
            parse_report[col] = {"non_null_before": n, "parsed_non_null": n, "failed": 0}
        else:
            parsed, stats = _parse_number_series(df[col])
            df[col] = parsed.fillna(0.0)
            parse_report[col] = stats

    if "codExercicioNum" not in df.columns:
        if "codExercicio" in df.columns:
            df["codExercicioNum"] = df["codExercicio"].map(_parse_year).astype("Int64")
        else:
            for cand in ["anoExercicio", "exercicio", "ano"]:
                if cand in df.columns:
                    df["codExercicioNum"] = df[cand].map(_parse_year).astype("Int64")
                    break
    else:
        df["codExercicioNum"] = _sanitize_int_range(df["codExercicioNum"], 1900, 2100)

    if "mesEmpenhoNum" not in df.columns:
        if "mesEmpenho" in df.columns:
            df["mesEmpenhoNum"] = df["mesEmpenho"].map(_parse_mes_emp).astype("Int64")
        elif "mes" in df.columns:
            df["mesEmpenhoNum"] = df["mes"].map(_parse_mes_emp).astype("Int64")
    else:
        df["mesEmpenhoNum"] = _sanitize_int_range(df["mesEmpenhoNum"], 1, 12)

    df.attrs["schema_version"] = 2
    df.attrs["time_cols"] = {"ano": "codExercicioNum", "mes": "mesEmpenhoNum"}
    df.attrs["parse_report_money"] = parse_report

    metric_cols = [c for c in ["totalEmpenhado", "totalLiquidado", "totalPago"] if c in df.columns]
    df.attrs["metric_cols"] = metric_cols

    entity_cols = [
        "descUnidadeOrcamentaria", "descricaoFuncao", "fonteRecurso",
        "dsNaturezaDespesa", "paoe", "razaoSocialCredor",
    ]
    present_entity_cols = [c for c in entity_cols if c in df.columns]
    df.attrs["entity_cols"] = present_entity_cols

    auto_aliases = _build_auto_aliases(df, present_entity_cols)

    manual_aliases: Dict[str, Dict[str, str]] = {
        "descUnidadeOrcamentaria": {
            "seplan": "Secretaria de Estado de Planejamento e Orçamento - SEPLAN",
            "seinf": "Secretaria de Estado da Infraestrutura - SEINF",
            "sesau": "Fundo Estadual de Saúde",
            "ale": "Assembleia Legislativa",
            "alerr": "Assembleia Legislativa",
            "seed": "Secretaria de Estado da Educação e Desporto - SEED",
            "sesp": "Secretaria de Estado de Segurança Pública - SESP",
            "iper": "IPER FINANCEIRO - INSTITUTO DE PREVIDÊNCIA DO ESTADO DE RORAIMA",
            "cbmrr": "CORPO DE BOMBEIROS MILITAR DE RORAIMA",
            "detran": "Departamento Estadual de Trânsito de Roraima",
            "aderr": "Agência de Defesa Agropecuária do Estado de Roraima",
            "iater": "Instituto de Assistência Técnica e Extensão Rural do Estado de Roraima - IATER",
            "iteraima": "Instituto de Terras e Colonização do Estado de Roraima",
            "pmrr": "Polícia Militar do Estado de Roraima",
            "fema": "Fundo Estadual do Meio Ambiente - FEMA",
        },
        "razaoSocialCredor": {
            "caerr": "Companhia de Água e Esgoto de Roraima - CAERR",
            "companhia de aguas": "Companhia de Água e Esgoto de Roraima - CAERR",
            "companhia de agua": "Companhia de Água e Esgoto de Roraima - CAERR",
            "boa vista energia": "RORAIMA ENERGIA S/A",
            "roraima energia": "RORAIMA ENERGIA S/A",
            "correios": "EMPRESA BRASILEIRA DE CORREIOS E TELEGRAFOS",
            "inss": "INSS - INSTITUTO NACIONAL DO SEGURO SOCIAL",
            "banco do brasil": "BANCO DO BRASIL S.A",
        },
        "dsNaturezaDespesa": {
            "diarias": "DIÁRIAS - CIVIL",
            "diaria": "DIÁRIAS - CIVIL",
            "diarias civil": "DIÁRIAS - CIVIL",
            "diarias militar": "DIÁRIAS - MILITAR",
        },
    }

    validated_aliases = _build_validated_aliases(df, auto_aliases, manual_aliases)

    natureza_aliases = _build_natureza_aliases(df)
    if "dsNaturezaDespesa" not in validated_aliases:
        validated_aliases["dsNaturezaDespesa"] = {}
    for k, v in natureza_aliases.items():
        if k not in validated_aliases["dsNaturezaDespesa"]:
            validated_aliases["dsNaturezaDespesa"][k] = v

    df.attrs["entity_aliases"] = validated_aliases

    if "codExercicioNum" in df.columns:
        anos = sorted({int(x) for x in df["codExercicioNum"].dropna().unique().tolist()})
        df.attrs["anos_disponiveis"] = [str(a) for a in anos]

    if "mesEmpenhoNum" in df.columns:
        meses = sorted({int(x) for x in df["mesEmpenhoNum"].dropna().unique().tolist()})
        df.attrs["meses_disponiveis"] = meses

    df.attrs["entity_index"] = _build_entity_index(df, present_entity_cols)

    fim = time.time()
    print(f"✅ Dados carregados em {fim - inicio:.2f}s — {len(df):,} linhas × {len(df.columns)} colunas")

    total_failed = sum(v.get("failed", 0) for v in parse_report.values())
    if total_failed > 0:
        print(f"⚠️  Falhas de parsing numérico: {total_failed} células → NaN.")

    if "codExercicioNum" in df.columns:
        na_year = int(df["codExercicioNum"].isna().sum())
        if na_year == 0:
            print(f"✅ codExercicioNum OK. Anos: {df.attrs.get('anos_disponiveis')}")
        else:
            print(f"⚠️  codExercicioNum: {na_year} linhas sem ano.")

    if "mesEmpenhoNum" in df.columns:
        na_month = int(df["mesEmpenhoNum"].isna().sum())
        if na_month == 0:
            print(f"✅ mesEmpenhoNum OK. Meses: {df.attrs.get('meses_disponiveis')}")
        else:
            print(f"⚠️  mesEmpenhoNum: {na_month} linhas sem mês.")

    total_aliases = sum(len(v) for v in validated_aliases.values())
    print(f"✅ Aliases: {total_aliases} validados.")

    return df


if __name__ == "__main__":
    df = carregar_dados()
    print("\nAnos:", df.attrs.get("anos_disponiveis"))
    print("Meses:", df.attrs.get("meses_disponiveis"))
    print("Aliases:")
    for col, als in df.attrs.get("entity_aliases", {}).items():
        if als:
            print(f"  {col}: {dict(list(als.items())[:5])}")
    diagnosticar_entidade(df, "CAERR")
    diagnosticar_entidade(df, "SEINF")
    print(df.head(3))
