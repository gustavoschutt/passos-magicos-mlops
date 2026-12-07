"""Unity Catalog table and column governance metadata (COMMENTs and tags) for Databricks."""

from __future__ import annotations

from typing import Any, Dict

from src.config import (
    BRONZE_TABLE,
    GOLD_TABLE,
    MONITORING_LOGS_TABLE,
    SILVER_TABLE,
)

TABLE_COMMENTS: Dict[str, str] = {
    BRONZE_TABLE: (
        "Camada Bronze PEDE 2022-2025 sem PII bruto (payload_json reprocessavel + hashes SHA-256 "
        "deterministas de RA e data de nascimento). Fonte auditada para reconstrucao integral da Silver."
    ),
    SILVER_TABLE: (
        "Camada Silver unificada PEDE 2022-2025: indicadores saneados [0, 10], fases harmonizadas na "
        "escala 2025, deduplicacao exata em 2025, linkage longitudinal 1:1 (2024->2025) e reconciliacao "
        "causal de ano_ingresso/tempo_passos (zero PII)."
    ),
    GOLD_TABLE: (
        "Camada Gold de transicoes longitudinais (t -> t+1) para treinamento (Dev 2022->2024) e teste "
        "Out-of-Time intocado (2024->2025). Zero data leakage e paridade 1:1 com contrato de inferencia."
    ),
    MONITORING_LOGS_TABLE: (
        "Telemetria de inferencia em producao (zero PII) com todas as 12 features numericas monitoradas "
        "e 4 categoricas para deteccao de Data/Categorical/Score Drift (PSI, KS e TVD)."
    ),
}

COLUMN_COMMENTS: Dict[str, Dict[str, str]] = {
    BRONZE_TABLE: {
        "ano_origem": "Ano da aba PEDE de origem (2022..2025).",
        "ra_hash": "Hash SHA-256 curto do RA escopado por ano (zero PII).",
        "ra_hash_global": "Hash SHA-256 determinista de RA para linkage 2022-2024 (zero PII).",
        "dob_hash": "Hash SHA-256 da data de nascimento normalizada (zero PII).",
        "payload_json": "Registro JSON completo sem colunas PII (Nome, Data de Nasc, Avaliador*, RA).",
    },
    SILVER_TABLE: {
        "ano": "Ano de referencia do ciclo PEDE (2022..2025).",
        "student_uid": "Identificador anonimizado longitudinal do estudante (zero PII).",
        "fase_ord_harmonizada": "Fase escolar harmonizada na escala PEDE 2025 (0=Alfa .. 11=Casa Magica .. 13=Formados).",
        "inde": "Indice de Desenvolvimento Educacional saneado no intervalo [0, 10].",
        "pedra_anterior": "Pedra observada no ciclo t-1 (Quartzo, Agata, Ametista, Topazio ou NULL se ingressante).",
        "tempo_passos": "Anos de permanencia reconciliados causalmente via cummin(ano_ingresso) ate o ano t.",
    },
    GOLD_TABLE: {
        "student_uid": "Chave anonimizada do estudante usada exclusivamente para StratifiedGroupKFold (nunca feature).",
        "split": "Particao temporal rigorosa: dev (2022->2023, 2023->2024) ou oot_test (2024->2025).",
        "risco_acompanhamento_t1": "Alvo binario prospectivo: 1 se INDE_{t+1} <= 6.0 ou (INDE_{t+1} <= 7.0 e delta <= -0.3).",
        "inde_t": "INDE consolidado no ciclo t (feature de entrada).",
        "pedra_anterior_t": "Pedra no ciclo t-1 disponivel no encerramento do ciclo t (opcional para ingressantes).",
    },
    MONITORING_LOGS_TABLE: {
        "request_id": "UUID unico da chamada de inferencia.",
        "inference_backend": "Backend executor (databricks_model_serving_rest ou mlflow_registry_pyfunc).",
        "status": "Status da requisicao (ok | validation_error | backend_error).",
        "risk_probability": "Probabilidade calibrada de risco de acompanhamento no ciclo t+1.",
        "priority_tier": "Faixa acionavel de triagem psicopedagogica.",
    },
}


def apply_unity_catalog_comments(spark: Any, table_name: str) -> int:
    """Apply Unity Catalog COMMENT metadata to a Delta table and its documented columns."""
    if spark is None:
        return 0
    applied = 0
    tbl_comment = TABLE_COMMENTS.get(table_name)
    if tbl_comment:
        safe_comment = tbl_comment.replace("'", "''")
        spark.sql(f"COMMENT ON TABLE {table_name} IS '{safe_comment}'")
        applied += 1

    col_comments = COLUMN_COMMENTS.get(table_name, {})
    for col_name, col_comment in col_comments.items():
        safe_col = col_comment.replace("'", "''")
        try:
            spark.sql(f"ALTER TABLE {table_name} ALTER COLUMN `{col_name}` COMMENT '{safe_col}'")
            applied += 1
        except Exception:
            pass
    return applied
