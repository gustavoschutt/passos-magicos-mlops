"""Bronze and Silver data ingestion, cleaning, harmonization, and longitudinal linkage.

Compatible with both Databricks Serverless (Delta tables in Unity Catalog)
and local execution (Parquet + JSON audit artifacts).
Design invariants:
- Bronze stores full non-PII row payloads (JSON) + deterministic cryptographic hashes
  (`ra_hash_global`, `ra_hash_year`, `dob_hash`), making Silver 100% reprocessable
  directly from Bronze Delta/Parquet without re-reading raw Excel files.
- Zero raw PII (`Nome`, `Data de Nasc`, `Avaliador*`, raw `RA`) is persisted to disk or logged.
- Deterministic canonical sorting on `load_dataframe` guarantees reproducible execution across
  Spark partitions and local Parquet.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.config import (
    BRONZE_TABLE,
    DATABRICKS_CATALOG,
    DATABRICKS_SCHEMA,
    PROJECT_ROOT,
    PathConfig,
    SILVER_TABLE,
    resolve_xlsx_path,
)
from src.quality import (
    QualityReport,
    check_allowed_values,
    check_longitudinal_monotonicity,
    check_max_duplicate_content,
    check_no_nulls,
    check_non_empty,
    check_numeric_range,
    check_required_columns,
    check_unique_key,
)

ANOMALY_TOKENS = {"#DIV/0!", "#N/A", "#VALUE!", "#REF!", "#NAME?", "INCLUIR", "N/A", ""}
PII_RAW_PATTERNS = ("nome", "data de nasc", "avaliador")
EXPECTED_SHEETS = ("PEDE2022", "PEDE2023", "PEDE2024", "PEDE2025")

# Phase harmonization onto 2025 academic scale (PEDE_Pontos_importantes_2025.pdf, p. 7-8)
PHASE_MAP_PRE_2025: Dict[str, float] = {
    "ALFA": 0.0,
    "0": 0.0,
    "1": 2.0,
    "2": 3.0,
    "3": 4.0,
    "4": 5.0,
    "5": 6.5,   # Split into Fases 6 e 7 in 2025
    "6": 8.5,   # Split into Fases 8 e 9 in 2025
    "7": 10.0,  # 7E (Casa Mágica precursor) handled explicitly -> 11.0
    "8": 12.0,  # Universitários
    "9": 13.0,  # Formados
}

PHASE_MAP_2025: Dict[str, float] = {
    "ALFA": 0.0,
    "0": 0.0,
    "1": 1.0,
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
    "5": 5.0,
    "6": 6.0,
    "7": 7.0,
    "8": 8.0,
    "9": 9.0,
    "10": 10.0,
    "11": 11.0,  # Casa Mágica
    "12": 12.0,  # Universitários
    "13": 13.0,  # Formados
}


def _sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _serialize_cell_for_bronze(val: Any) -> Any:
    """Serialize an arbitrary Excel cell value into JSON-safe form without losing 1900-01-XX dates."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (pd.Timestamp, dt.datetime)):
        return val.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(val, dt.date):
        return val.strftime("%Y-%m-%d")
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Convert raw object series to float, turning Excel error strings & 'INCLUIR' into NaN."""
    cleaned = series.copy()
    mask_str = cleaned.map(lambda v: isinstance(v, str))
    if mask_str.any():
        upper_vals = cleaned[mask_str].str.strip().str.upper()
        bad_idx = upper_vals[upper_vals.isin(ANOMALY_TOKENS)].index
        cleaned.loc[bad_idx] = np.nan
    return pd.to_numeric(cleaned, errors="coerce")


def _clean_idade_series(series: pd.Series) -> Tuple[pd.Series, int]:
    """Fix PEDE2023 Excel date serialization bug where ages 7..26 were stored as 1900-01-XX."""
    fixed_count = 0
    out_vals = []
    iso_1900_re = re.compile(r"^1900-01-(\d{2})(?:[T\s].*)?$")
    for v in series:
        if pd.isna(v):
            out_vals.append(np.nan)
        elif isinstance(v, (pd.Timestamp, dt.datetime, dt.date)):
            if v.year == 1900 and v.month == 1:
                out_vals.append(float(v.day))
                fixed_count += 1
            else:
                out_vals.append(np.nan)
        elif isinstance(v, str):
            m = iso_1900_re.match(v.strip())
            if m:
                out_vals.append(float(int(m.group(1))))
                fixed_count += 1
            else:
                try:
                    out_vals.append(float(v))
                except (TypeError, ValueError):
                    out_vals.append(np.nan)
        else:
            try:
                out_vals.append(float(v))
            except (TypeError, ValueError):
                out_vals.append(np.nan)
    return pd.Series(out_vals, index=series.index, dtype="float64"), fixed_count


def _clamp_indicator_rounding(
    series: pd.Series, upper_tolerance: float = 10.05
) -> Tuple[pd.Series, int]:
    """Clamp minor questionnaire rounding overflows (e.g. 10.01 / 10.002) to 10.0.

    Values > upper_tolerance or < 0.0 are NOT silently fixed so quality assertions catch them.
    """
    mask = (series > 10.0) & (series <= upper_tolerance)
    count = int(mask.sum())
    if count > 0:
        series = series.where(~mask, 10.0)
    return series, count


def _normalize_genero(series: pd.Series) -> pd.Series:
    mapping = {
        "Menina": "Feminino",
        "Menino": "Masculino",
        "Feminino": "Feminino",
        "Masculino": "Masculino",
    }
    return series.astype(str).str.strip().map(mapping).fillna("Desconhecido")


def _normalize_pedra(series: pd.Series) -> pd.Series:
    mapping = {
        "Quartzo": "Quartzo",
        "Ágata": "Ágata",
        "Agata": "Ágata",
        "Ametista": "Ametista",
        "Topázio": "Topázio",
        "Topazio": "Topázio",
    }
    return series.map(
        lambda v: mapping.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan
    )


def _normalize_instituicao(series: pd.Series) -> pd.Series:
    def _classify(val: Any) -> str:
        if pd.isna(val):
            return "Nao_Informado"
        s = str(val).strip().lower()
        if "pública" in s or "publica" in s:
            return "Publica"
        if any(k in s for k in ("bolsa", "apadrinhamento", "parceira", "decisão", "decisao", "jp ii")):
            return "Privada_Bolsa_Parceria"
        if "privada" in s:
            return "Privada_Outros"
        if "concluiu" in s or "universit" in s:
            return "Concluiu_EM_Univ"
        return "Outros"

    return series.map(_classify)


def _parse_phase_row(
    fase_raw: Any, year: int, turma_raw: Any = None
) -> Tuple[float, int, int]:
    """Return (fase_ord_harmonizada, eh_casa_magica, eh_universitario_ou_formado)."""
    s = str(fase_raw).strip().upper()
    turma_s = (
        str(turma_raw).strip().upper()
        if turma_raw is not None and pd.notna(turma_raw)
        else ""
    )
    if s.startswith("ALFA"):
        key = "ALFA"
    else:
        m = re.search(r"(\d+)", s)
        key = m.group(1) if m else s

    if year < 2025:
        if s == "7E" or turma_s == "7E":
            return 11.0, 1, 0
        ord_val = PHASE_MAP_PRE_2025.get(key, np.nan)
        eh_cm = 0
        eh_univ = 1 if key in ("8", "9") else 0
        return ord_val, eh_cm, eh_univ

    ord_val = PHASE_MAP_2025.get(key, np.nan)
    eh_cm = 1 if key == "11" else 0
    eh_univ = 1 if key in ("12", "13") else 0
    return ord_val, eh_cm, eh_univ


def _hash_dob(series: pd.Series) -> pd.Series:
    dt_str = pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")
    return dt_str.map(lambda s: _sha256_short(f"dob:{s}") if pd.notna(s) else np.nan)


def _prepare_dataframe_for_spark(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Any]:
    """Convert pandas DataFrame to Spark-Connect-safe Python records (NaN -> SQL NULL) + StructType."""
    field_specs: list[Tuple[str, str]] = []
    col_kinds: Dict[str, str] = {}
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_bool_dtype(dtype):
            kind = "boolean"
        elif pd.api.types.is_integer_dtype(dtype):
            kind = "long"
        elif pd.api.types.is_float_dtype(dtype):
            kind = "double"
        else:
            kind = "string"
        field_specs.append((col, kind))
        col_kinds[col] = kind

    cols = list(df.columns)
    records: list[Dict[str, Any]] = []
    for raw_tuple in df.itertuples(index=False, name=None):
        rec: Dict[str, Any] = {}
        for col, val in zip(cols, raw_tuple):
            if val is None or pd.isna(val):
                rec[col] = None
            else:
                kind = col_kinds[col]
                if kind == "boolean":
                    rec[col] = bool(val)
                elif kind == "long":
                    rec[col] = int(val)
                elif kind == "double":
                    rec[col] = float(val)
                else:
                    rec[col] = str(val)
        records.append(rec)

    try:
        from pyspark.sql import types as T

        type_map = {
            "boolean": T.BooleanType(),
            "long": T.LongType(),
            "double": T.DoubleType(),
            "string": T.StringType(),
        }
        schema = T.StructType(
            [T.StructField(name, type_map[kind], nullable=True) for name, kind in field_specs]
        )
    except ImportError:
        schema = None

    return records, schema


def save_dataframe(
    df: pd.DataFrame,
    table_name: str,
    local_parquet_path: Path,
    spark: Any = None,
) -> str:
    """Persist DataFrame to Databricks Delta (Unity Catalog) or local Parquet."""
    if spark is not None:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}")
        clean_df, spark_schema = _prepare_dataframe_for_spark(df)
        sdf = (
            spark.createDataFrame(clean_df, schema=spark_schema)
            if spark_schema is not None
            else spark.createDataFrame(clean_df)
        )
        (
            sdf.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(table_name)
        )
        return table_name

    local_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(local_parquet_path, index=False)
    try:
        return local_parquet_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(local_parquet_path)


def _canonical_sort_dataframe(
    df: pd.DataFrame, sort_by: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    """Apply deterministic row ordering to eliminate Spark partition order non-determinism."""
    if sort_by:
        cols = [c for c in sort_by if c in df.columns]
    else:
        candidates = (
            ["ano_origem", "row_index"],
            ["ano", "student_uid"],
            ["ano_t", "student_uid"],
            ["timestamp_utc", "request_id"],
        )
        cols = []
        for cand in candidates:
            if all(c in df.columns for c in cand):
                cols = cand
                break
    if cols:
        return df.sort_values(cols, kind="mergesort").reset_index(drop=True)
    return df.reset_index(drop=True)


def load_dataframe(
    table_name: str,
    local_parquet_path: Path,
    spark: Any = None,
    sort_by: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load DataFrame from Databricks Delta (Unity Catalog) or local Parquet with deterministic sort."""
    if spark is not None:
        df = spark.table(table_name).toPandas()
        # Spark Connect attaches non-JSON-serializable PlanMetrics to df.attrs; clear before parquet/serialization
        df.attrs = {}
        return _canonical_sort_dataframe(df, sort_by=sort_by)
    if not local_parquet_path.is_file():
        raise FileNotFoundError(f"Tabela local não encontrada: {local_parquet_path}")
    df = pd.read_parquet(local_parquet_path)
    df.attrs = {}
    return _canonical_sort_dataframe(df, sort_by=sort_by)


def ingest_bronze_from_excel(
    xlsx_path: str | Path | None = None,
    path_config: Optional[PathConfig] = None,
    spark: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], QualityReport]:
    """Read raw PEDE 2022-2025 Excel sheets, audit anomalies, and persist reprocessable non-PII Bronze."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()
    resolved_path = resolve_xlsx_path(xlsx_path)

    bronze_audit: Dict[str, Any] = {
        "source_filename": resolved_path.name,
        "source_sha256": _file_sha256(resolved_path),
        "ingested_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reprocessable_from_bronze": True,
        "pii_stripped_patterns": list(PII_RAW_PATTERNS) + ["RA (hashed only)"],
        "sheets": {},
    }
    report = QualityReport(layer="bronze")

    bronze_chunks: List[pd.DataFrame] = []
    for sheet_name in EXPECTED_SHEETS:
        year = int(sheet_name.replace("PEDE", ""))
        df = pd.read_excel(resolved_path, sheet_name=sheet_name, dtype=object)

        atingiu_non_null = int(df["Atingiu PV"].notna().sum()) if "Atingiu PV" in df.columns else 0
        atingiu_null_pct = round((1.0 - atingiu_non_null / max(len(df), 1)) * 100.0, 2)
        inde_col = f"INDE {year}" if f"INDE {year}" in df.columns else f"INDE {str(year)[2:]}"
        incluir_cnt = int((df[inde_col].astype(str).str.strip().str.upper() == "INCLUIR").sum())

        dob_hash_s = _hash_dob(df["Data de Nasc"]) if "Data de Nasc" in df.columns else pd.Series(np.nan, index=df.index)
        genero_norm = _normalize_genero(df["Gênero"])
        inde_r6 = _clean_numeric_series(df[inde_col]).round(6)
        inde_prev_r6 = (
            _clean_numeric_series(df["INDE 24"]).round(6)
            if year == 2025 and "INDE 24" in df.columns
            else pd.Series(np.nan, index=df.index)
        )

        # Audit content duplicates (catches duplicate student across distinct RAs like RA-325/RA-536)
        dup_probe = pd.DataFrame(
            {
                "dob_hash": dob_hash_s,
                "genero": genero_norm,
                "ano_ingresso": _clean_numeric_series(df["Ano ingresso"]),
                "inde_r6": inde_r6,
                "inde_prev_r6": inde_prev_r6,
            }
        )
        subset_cols = (
            ["dob_hash", "genero", "ano_ingresso", "inde_prev_r6", "inde_r6"]
            if year == 2025
            else ["dob_hash", "genero", "ano_ingresso", "inde_r6"]
        )
        # Allow <= 1 known duplicate pair in raw PEDE2025 (RA-325/RA-536) so Bronze audits it and Silver deduplicates it
        dup_check = check_max_duplicate_content(
            dup_probe,
            layer=f"bronze_{sheet_name}",
            subset_columns=subset_cols,
            max_duplicate_rows=1 if year == 2025 else 0,
            check_name=f"content_duplicates_{sheet_name}",
        )

        bronze_audit["sheets"][sheet_name] = {
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "unique_ra": int(df["RA"].astype(str).str.strip().nunique()),
            "content_duplicate_rows_detected": int(dup_check.observed),
            "atingiu_pv_non_null": atingiu_non_null,
            "atingiu_pv_null_pct": atingiu_null_pct,
            "inde_incluir_tokens": incluir_cnt,
        }
        report.add(check_non_empty(df, layer=f"bronze_{sheet_name}", min_rows=500))
        report.add(check_required_columns(df, layer=f"bronze_{sheet_name}", required_columns=["RA", "Fase", inde_col]))
        report.add(check_unique_key(df, layer=f"bronze_{sheet_name}", key_columns=["RA"]))
        report.add(dup_check)

        # Persist full non-PII payload JSON (strip RA, Nome, Data de Nasc, Avaliador*)
        safe_cols = [
            c for c in df.columns
            if str(c).strip().upper() != "RA"
            and not any(pat in str(c).lower() for pat in PII_RAW_PATTERNS)
        ]
        payload_jsons = [
            json.dumps(
                {str(c): _serialize_cell_for_bronze(row_vals[i]) for i, c in enumerate(safe_cols)},
                ensure_ascii=False,
            )
            for row_vals in df[safe_cols].itertuples(index=False, name=None)
        ]
        ra_clean = df["RA"].astype(str).str.strip()
        sub = pd.DataFrame(
            {
                "ano_origem": int(year),
                "row_index": np.arange(len(df), dtype=np.int64),
                "ra_hash": ra_clean.map(lambda x: _sha256_short(f"{year}:{x}")),
                "ra_hash_global": ra_clean.map(lambda x: _sha256_short(f"pede_ra_v1:{x}")),
                "dob_hash": dob_hash_s,
                "fase_raw": df["Fase"].astype(str),
                "inde_raw": df[inde_col].astype(str),
                "atingiu_pv_raw": df["Atingiu PV"].astype(str) if "Atingiu PV" in df.columns else "nan",
                "n_cols_origem": int(len(safe_cols)),
                "payload_json": payload_jsons,
            }
        )
        bronze_chunks.append(sub)

    bronze_df = pd.concat(bronze_chunks, ignore_index=True)
    bronze_df = _canonical_sort_dataframe(bronze_df, sort_by=["ano_origem", "row_index"])
    bronze_audit["total_raw_rows"] = int(len(bronze_df))

    report.assert_passed()
    bronze_target = save_dataframe(
        bronze_df,
        BRONZE_TABLE,
        paths.local_lakehouse_dir / "bronze_pede_raw.parquet",
        spark=spark,
    )
    bronze_audit["persisted_target"] = bronze_target
    (paths.artifacts_dir / "bronze_audit.json").write_text(
        json.dumps(bronze_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report.save_json(paths.artifacts_dir / "quality_report_bronze.json")
    return bronze_df, bronze_audit, report


def _expand_bronze_year(bronze_year_df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct a year DataFrame strictly from Bronze non-PII payload_json + hashes."""
    ordered = bronze_year_df.sort_values("row_index", kind="mergesort").reset_index(drop=True)
    records = [json.loads(js) for js in ordered["payload_json"]]
    expanded = pd.DataFrame(records)
    expanded["_ra_hash_global"] = ordered["ra_hash_global"].to_numpy()
    expanded["_ra_hash_year"] = ordered["ra_hash"].to_numpy()
    expanded["_dob_hash"] = ordered["dob_hash"].to_numpy()
    return expanded


def _standardize_year_sheet(df: pd.DataFrame, year: int) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Standardize a single PEDE year sheet (from Bronze or legacy DataFrame) into Silver schema."""
    inde_col = f"INDE {year}" if f"INDE {year}" in df.columns else f"INDE {str(year)[2:]}"
    pedra_col = f"Pedra {year}" if f"Pedra {year}" in df.columns else f"Pedra {str(year)[2:]}"
    prev_pedra_col = f"Pedra {str(year - 1)[2:]}"
    idade_col = "Idade 22" if year == 2022 else "Idade"
    defas_col = "Defas" if year == 2022 else "Defasagem"
    mat_col = "Matem" if year == 2022 else "Mat"
    por_col = "Portug" if year == 2022 else "Por"
    ing_col = "Inglês" if year == 2022 else "Ing"

    idade_clean, idade_date_fixes = _clean_idade_series(df[idade_col])
    ano_ingresso = _clean_numeric_series(df["Ano ingresso"])
    tempo_passos = (float(year) - ano_ingresso).clip(lower=0.0)

    turma_series = (
        df["Turma"]
        if "Turma" in df.columns
        else pd.Series([None] * len(df), index=df.index)
    )
    parsed_phases = [
        _parse_phase_row(f_val, year, t_val)
        for f_val, t_val in zip(df["Fase"], turma_series)
    ]
    fase_ord = [p[0] for p in parsed_phases]
    eh_cm = [p[1] for p in parsed_phases]
    eh_univ = [p[2] for p in parsed_phases]

    if "_ra_hash_global" in df.columns:
        ra_hash_global = df["_ra_hash_global"]
        ra_hash_year = df["_ra_hash_year"]
        dob_hash = df["_dob_hash"]
    else:
        ra_clean = df["RA"].astype(str).str.strip()
        ra_hash_global = ra_clean.map(lambda ra: _sha256_short(f"pede_ra_v1:{ra}"))
        ra_hash_year = ra_clean.map(lambda ra: _sha256_short(f"{year}:{ra}"))
        dob_hash = _hash_dob(df["Data de Nasc"]) if "Data de Nasc" in df.columns else pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(
        {
            "ano": int(year),
            "_ra_hash_global": ra_hash_global.to_numpy(),
            "_ra_hash_year": ra_hash_year.to_numpy(),
            "_dob_hash": dob_hash.to_numpy(),
            "fase_raw": df["Fase"].astype(str).str.strip(),
            "fase_ord_harmonizada": pd.Series(fase_ord, dtype="float64"),
            "eh_casa_magica": pd.Series(eh_cm, dtype="int64"),
            "eh_universitario_ou_formado": pd.Series(eh_univ, dtype="int64"),
            "inde": _clean_numeric_series(df[inde_col]),
            "pedra": _normalize_pedra(df[pedra_col]),
            "pedra_anterior": (
                _normalize_pedra(df[prev_pedra_col])
                if prev_pedra_col in df.columns
                else pd.Series(np.nan, index=df.index, dtype="object")
            ),
            "ian": _clean_numeric_series(df["IAN"]),
            "ida": _clean_numeric_series(df["IDA"]),
            "ieg": _clean_numeric_series(df["IEG"]),
            "iaa": _clean_numeric_series(df["IAA"]),
            "ips": _clean_numeric_series(df["IPS"]),
            "ipp": _clean_numeric_series(df["IPP"]) if "IPP" in df.columns else pd.Series(np.nan, index=df.index),
            "ipv": _clean_numeric_series(df["IPV"]),
            "defasagem": _clean_numeric_series(df[defas_col]),
            "mat": _clean_numeric_series(df[mat_col]),
            "por": _clean_numeric_series(df[por_col]),
            "ing": _clean_numeric_series(df[ing_col]),
            "num_av": _clean_numeric_series(df["Nº Av"]),
            "idade": idade_clean,
            "ano_ingresso": ano_ingresso,
            "tempo_passos": tempo_passos,
            "genero": _normalize_genero(df["Gênero"]),
            "tipo_instituicao": _normalize_instituicao(df["Instituição de ensino"]),
            "_inde_24_prev": _clean_numeric_series(df["INDE 24"]) if year == 2025 and "INDE 24" in df.columns else pd.Series(np.nan, index=df.index),
        }
    )

    clamped_total = 0
    for col in ("inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "mat", "por", "ing"):
        out[col], cnt = _clamp_indicator_rounding(out[col])
        clamped_total += cnt

    stats = {
        "idade_date_bug_fixed": idade_date_fixes,
        "clamped_rounding_overflows": clamped_total,
        "casa_magica_count": int(sum(eh_cm)),
        "pedra_anterior_non_null": int(out["pedra_anterior"].notna().sum()),
    }
    return out, stats


def build_silver_unified(
    bronze_source: Optional[Union[pd.DataFrame, Dict[int, pd.DataFrame]]] = None,
    path_config: Optional[PathConfig] = None,
    spark: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], QualityReport]:
    """Clean, harmonize, deduplicate, and reconstruct longitudinal student_uid strictly from Bronze."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()

    if bronze_source is None:
        bronze_df = load_dataframe(
            BRONZE_TABLE,
            paths.local_lakehouse_dir / "bronze_pede_raw.parquet",
            spark=spark,
            sort_by=["ano_origem", "row_index"],
        )
        sheets_by_year = {
            int(yr): _expand_bronze_year(grp)
            for yr, grp in bronze_df.groupby("ano_origem", sort=True)
        }
        reprocessed_from_bronze = True
    elif isinstance(bronze_source, pd.DataFrame):
        sheets_by_year = {
            int(yr): _expand_bronze_year(grp)
            for yr, grp in bronze_source.groupby("ano_origem", sort=True)
        }
        reprocessed_from_bronze = True
    else:
        sheets_by_year = bronze_source
        reprocessed_from_bronze = False

    yearly_frames: Dict[int, pd.DataFrame] = {}
    silver_audit: Dict[str, Any] = {
        "reprocessed_from_bronze": reprocessed_from_bronze,
        "by_year": {},
    }

    for year in sorted(sheets_by_year.keys()):
        std_df, stats = _standardize_year_sheet(sheets_by_year[year], year)
        yearly_frames[year] = std_df
        silver_audit["by_year"][str(year)] = stats

    # Deterministic student_uid for 2022-2024 (RA verified consistent 600/600 & 690/690)
    for yr in (2022, 2023, 2024):
        yearly_frames[yr]["student_uid"] = yearly_frames[yr]["_ra_hash_global"]

    # Deduplicate PEDE2025 exact duplicate students (RA-325 / RA-536) before linkage
    df25 = yearly_frames[2025].copy()
    df25["_inde_prev_r6"] = df25["_inde_24_prev"].round(6)
    df25["_inde_r6"] = df25["inde"].round(6)
    before_dedup = len(df25)
    has_prev = df25["_inde_prev_r6"].notna() & df25["_dob_hash"].notna()
    dup_mask = pd.Series(False, index=df25.index)
    dup_mask.loc[has_prev] = df25.loc[has_prev].duplicated(
        subset=["_dob_hash", "genero", "ano_ingresso", "_inde_prev_r6", "_inde_r6"],
        keep="first",
    )
    df25 = df25.loc[~dup_mask].copy()
    dedup_removed = before_dedup - len(df25)
    silver_audit["dedup_removed_2025"] = int(dedup_removed)

    # Deterministic 2024 -> 2025 linkage via (_dob_hash, genero, round(inde_24, 6))
    df24 = yearly_frames[2024]
    df24_valid = df24[df24["inde"].notna() & df24["_dob_hash"].notna()].copy()
    df24_valid["_inde_r6"] = df24_valid["inde"].round(6)
    df24_lookup_df = df24_valid.drop_duplicates(
        subset=["_dob_hash", "genero", "_inde_r6"], keep=False
    )
    lookup_24 = dict(
        zip(
            zip(df24_lookup_df["_dob_hash"], df24_lookup_df["genero"], df24_lookup_df["_inde_r6"]),
            df24_lookup_df["student_uid"],
        )
    )

    linked_uids = []
    linked_count = 0
    for dob_h, gen, inde_prev, ra_yr_h in zip(
        df25["_dob_hash"], df25["genero"], df25["_inde_prev_r6"], df25["_ra_hash_year"]
    ):
        key = (dob_h, gen, inde_prev)
        if pd.notna(inde_prev) and key in lookup_24:
            linked_uids.append(lookup_24[key])
            linked_count += 1
        else:
            linked_uids.append(_sha256_short(f"pede_2025_only:{ra_yr_h}"))
    df25["student_uid"] = linked_uids
    yearly_frames[2025] = df25
    silver_audit["linked_2024_to_2025_students"] = int(linked_count)

    # Audit 2025 veterans (ano_ingresso <= 2024) that had null INDE 24 and could not be linked 1:1
    unlinked_veterans_2025 = int(
        ((df25["ano_ingresso"] <= 2024) & df25["_inde_prev_r6"].isna()).sum()
    )
    silver_audit["unlinked_2025_veterans_null_inde24"] = unlinked_veterans_2025

    # Combine all years with helper audit columns to audit longitudinal consistency
    combined = pd.concat(
        [yearly_frames[yr] for yr in sorted(yearly_frames.keys())],
        ignore_index=True,
    )
    combined = combined.sort_values(["student_uid", "ano"], kind="mergesort").reset_index(drop=True)

    # Audit cross-year gender & DOB mismatches across longitudinal student_uid
    gender_nunique = combined.groupby("student_uid")["genero"].nunique()
    dob_nunique = combined.dropna(subset=["_dob_hash"]).groupby("student_uid")["_dob_hash"].nunique()
    silver_audit["longitudinal_audit"] = {
        "students_with_gender_mismatch_across_years": int((gender_nunique > 1).sum()),
        "students_with_dob_hash_mismatch_across_years": int((dob_nunique > 1).sum()),
        "unlinked_2025_veterans_null_inde24": unlinked_veterans_2025,
    }

    # Causal longitudinal reconciliation of ano_ingresso (strictly using years <= current year):
    # PEDE2024 and PEDE2025 truncated Ano ingresso >= 2021 for veteran students, causing artificial
    # backward jumps in tempo_passos. cummin() ordered by ano fixes this with ZERO future leakage.
    ano_ingresso_raw = combined["ano_ingresso"].copy()
    ano_ingresso_reconciled = combined.groupby("student_uid")["ano_ingresso"].cummin()
    reconciled_mask = (ano_ingresso_reconciled != ano_ingresso_raw) & ano_ingresso_raw.notna()
    combined["ano_ingresso"] = ano_ingresso_reconciled
    combined["tempo_passos"] = (combined["ano"].astype(float) - combined["ano_ingresso"]).clip(lower=0.0)
    silver_audit["longitudinal_audit"]["ano_ingresso_reconciled_rows"] = int(reconciled_mask.sum())

    # Drop internal raw/hash linkage helper columns (zero PII in Silver!)
    silver_cols = [
        "ano",
        "student_uid",
        "fase_raw",
        "fase_ord_harmonizada",
        "eh_casa_magica",
        "eh_universitario_ou_formado",
        "inde",
        "pedra",
        "pedra_anterior",
        "ian",
        "ida",
        "ieg",
        "iaa",
        "ips",
        "ipp",
        "ipv",
        "defasagem",
        "mat",
        "por",
        "ing",
        "num_av",
        "idade",
        "ano_ingresso",
        "tempo_passos",
        "genero",
        "tipo_instituicao",
    ]
    silver_df = _canonical_sort_dataframe(combined[silver_cols].copy(), sort_by=["ano", "student_uid"])

    # Run strict Silver Data Quality suite (expanded with MED-04 checks)
    report = QualityReport(layer="silver")
    report.add(check_non_empty(silver_df, layer="silver", min_rows=4000))
    report.add(check_required_columns(silver_df, layer="silver", required_columns=silver_cols))
    report.add(
        check_no_nulls(
            silver_df,
            layer="silver",
            columns=["ano", "student_uid", "fase_ord_harmonizada", "idade", "ano_ingresso", "tempo_passos", "genero"],
        )
    )
    report.add(check_unique_key(silver_df, layer="silver", key_columns=["ano", "student_uid"]))
    for ind_col in ("inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "mat", "por", "ing"):
        report.add(check_numeric_range(silver_df, layer="silver", column=ind_col, min_val=0.0, max_val=10.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="idade", min_val=5.0, max_val=35.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="tempo_passos", min_val=0.0, max_val=15.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="defasagem", min_val=-8.0, max_val=5.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="num_av", min_val=0.0, max_val=10.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="ano_ingresso", min_val=2015.0, max_val=2025.0))
    report.add(check_numeric_range(silver_df, layer="silver", column="fase_ord_harmonizada", min_val=0.0, max_val=13.0))
    report.add(
        check_longitudinal_monotonicity(
            silver_df,
            layer="silver",
            entity_col="student_uid",
            time_col="ano",
            value_col="tempo_passos",
            allow_equal=True,
        )
    )
    report.add(
        check_allowed_values(
            silver_df,
            layer="silver",
            column="genero",
            allowed=["Feminino", "Masculino"],
            allow_null=False,
        )
    )
    report.add(
        check_allowed_values(
            silver_df,
            layer="silver",
            column="pedra",
            allowed=["Quartzo", "Ágata", "Ametista", "Topázio"],
            allow_null=True,
        )
    )
    report.add(
        check_allowed_values(
            silver_df,
            layer="silver",
            column="pedra_anterior",
            allowed=["Quartzo", "Ágata", "Ametista", "Topázio"],
            allow_null=True,
        )
    )
    report.assert_passed()

    silver_target = save_dataframe(
        silver_df,
        SILVER_TABLE,
        paths.local_lakehouse_dir / "silver_pede_unified.parquet",
        spark=spark,
    )
    silver_audit["silver_rows"] = int(len(silver_df))
    silver_audit["persisted_target"] = silver_target
    (paths.artifacts_dir / "silver_audit.json").write_text(
        json.dumps(silver_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report.save_json(paths.artifacts_dir / "quality_report_silver.json")
    return silver_df, silver_audit, report
