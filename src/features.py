"""Gold longitudinal feature engineering (t -> t+1) with zero leakage and training-serving parity."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODEL_FEATURES,
    AMETISTA_CUTOFF,
    DEV_TRANSITIONS,
    DROP_DELTA_CUTOFF,
    GOLD_TABLE,
    OOT_TRANSITIONS,
    PathConfig,
    QUARTZO_CUTOFF,
    TARGET_COL,
)
from src.data import save_dataframe
from src.quality import (
    QualityReport,
    check_binary_target_integrity,
    check_layer_consistency,
    check_no_nulls,
    check_non_empty,
    check_numeric_range,
    check_required_columns,
    check_unique_key,
    check_zero_leakage_columns,
)


def _bucket_fase_grupo(fase_ord: pd.Series) -> pd.Series:
    def _map(val: Any) -> str:
        if pd.isna(val):
            return "Desconhecida"
        v = float(val)
        if v <= 5.0:
            return "Alfa_a_F4"
        if v <= 7.5:
            return "F5_a_F7"
        return "F8_ou_Superior"

    return fase_ord.map(_map)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic intra-cycle (t) feature engineering shared identically by training and serving.

    Expects raw `_t` columns from cycle t only; NEVER reads any t+1 column.
    """
    out = df.copy()

    # Academic grade average across available subjects
    out["media_notas_t"] = out[["mat_t", "por_t", "ing_t"]].mean(axis=1, skipna=True)

    # Indicator dispersion & floor across the 7 PEDE dimensions
    ind_cols = ["ian_t", "ida_t", "ieg_t", "iaa_t", "ips_t", "ipp_t", "ipv_t"]
    out["min_indicador_t"] = out[ind_cols].min(axis=1, skipna=True)
    out["std_indicadores_t"] = out[ind_cols].std(axis=1, skipna=True)

    # Diagnostic gaps & domain composites within cycle t (associations, not causal claims)
    out["gap_auto_desempenho_t"] = out["iaa_t"] - out["ida_t"]
    out["gap_engajamento_desempenho_t"] = out["ieg_t"] - out["ida_t"]
    out["razao_ida_ieg_t"] = out["ida_t"] / (out["ieg_t"].fillna(0.0) + 0.5)
    out["dist_quartzo_t"] = out["inde_t"] - QUARTZO_CUTOFF
    out["dist_ametista_t"] = out["inde_t"] - AMETISTA_CUTOFF
    out["academic_composite_t"] = (
        0.5 * out["ida_t"] + 0.3 * out["ieg_t"] + 0.2 * out["ipv_t"]
    )
    out["psychosocial_composite_t"] = 0.5 * out["ips_t"] + 0.5 * out["iaa_t"]
    out["count_ind_below_6_t"] = (
        out[["ian_t", "ida_t", "ieg_t", "iaa_t", "ips_t", "ipv_t"]] < QUARTZO_CUTOFF
    ).sum(axis=1).astype("float64")

    # Structural flags available at end of cycle t (float64 for MLflow nullable-schema safety)
    out["eh_casa_magica_t"] = out["eh_casa_magica_t"].astype("float64")
    out["tem_nota_ingles_t"] = out["ing_t"].notna().astype("float64")
    out["abaixo_ametista_t"] = (out["inde_t"] < AMETISTA_CUTOFF).astype("float64")
    out["em_quartzo_t"] = (out["inde_t"] < QUARTZO_CUTOFF).astype("float64")
    out["fase_grupo_t"] = _bucket_fase_grupo(out["fase_ord_t"])

    return out


def compute_official_target(inde_t: pd.Series, inde_t1: pd.Series) -> pd.Series:
    """Compute official prospective binary target risco_acompanhamento_t1.

    Raises ValueError if any input is NaN (never silently collapses NaN into 0 or 1).
    """
    if inde_t.isna().any() or inde_t1.isna().any():
        raise ValueError(
            "compute_official_target recebeu valores nulos em inde_t ou inde_t1. "
            "Nunca colapse NaN silenciosamente na classe positiva ou negativa."
        )
    delta_inde = inde_t1 - inde_t
    is_risk = (inde_t1 < QUARTZO_CUTOFF) | (
        (inde_t1 < AMETISTA_CUTOFF) & (delta_inde <= DROP_DELTA_CUTOFF)
    )
    return is_risk.astype("int64")


def build_gold_transitions(
    silver_df: pd.DataFrame,
    bronze_total_rows: int,
    dedup_removed_rows: int,
    path_config: Optional[PathConfig] = None,
    spark: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], QualityReport]:
    """Build Gold longitudinal t -> t+1 transition dataset and enforce strict quality & leakage checks."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()

    all_transitions = list(DEV_TRANSITIONS) + list(OOT_TRANSITIONS)
    frames = []
    audit: Dict[str, Any] = {"transitions": {}}

    for yr_t, yr_t1 in all_transitions:
        df_t = silver_df[silver_df["ano"] == yr_t].copy()
        df_t1 = silver_df[silver_df["ano"] == yr_t1][
            ["student_uid", "inde", "pedra", "fase_ord_harmonizada", "eh_casa_magica"]
        ].copy()

        merged = df_t.merge(df_t1, on="student_uid", how="inner", suffixes=("", "_next"))
        n_matched = len(merged)
        n_missing_inde_t = int(merged["inde"].isna().sum())
        n_missing_inde_t1 = int(merged["inde_next"].isna().sum())

        # Keep strictly observable labels (both INDE_t and INDE_{t+1} non-null)
        valid = merged[merged["inde"].notna() & merged["inde_next"].notna()].copy()
        split_label = "dev" if (yr_t, yr_t1) in DEV_TRANSITIONS else "oot_test"

        gold_chunk = pd.DataFrame(
            {
                "student_uid": valid["student_uid"],
                "ano_t": int(yr_t),
                "ano_t1": int(yr_t1),
                "split": split_label,
                # Cycle t features ONLY
                "inde_t": valid["inde"].astype("float64"),
                "ian_t": valid["ian"].astype("float64"),
                "ida_t": valid["ida"].astype("float64"),
                "ieg_t": valid["ieg"].astype("float64"),
                "iaa_t": valid["iaa"].astype("float64"),
                "ips_t": valid["ips"].astype("float64"),
                "ipp_t": valid["ipp"].astype("float64"),
                "ipv_t": valid["ipv"].astype("float64"),
                "defasagem_t": valid["defasagem"].astype("float64"),
                "idade_t": valid["idade"].astype("float64"),
                "tempo_passos_t": valid["tempo_passos"].astype("float64"),
                "fase_ord_t": valid["fase_ord_harmonizada"].astype("float64"),
                "eh_casa_magica_t": valid["eh_casa_magica"].astype("int64"),
                "mat_t": valid["mat"].astype("float64"),
                "por_t": valid["por"].astype("float64"),
                "ing_t": valid["ing"].astype("float64"),
                "num_av_t": valid["num_av"].astype("float64"),
                "genero_t": valid["genero"].astype(str),
                "tipo_instituicao_t": valid["tipo_instituicao"].astype(str),
                # Target & audit metadata (NEVER passed to model features!)
                "inde_t1": valid["inde_next"].astype("float64"),
                "delta_inde_t1": (valid["inde_next"] - valid["inde"]).astype("float64"),
                "eh_casa_magica_t1": valid["eh_casa_magica_next"].astype("int64"),
            }
        )
        gold_chunk[TARGET_COL] = compute_official_target(
            gold_chunk["inde_t"], gold_chunk["inde_t1"]
        )
        frames.append(gold_chunk)

        pos_cnt = int(gold_chunk[TARGET_COL].sum())
        audit["transitions"][f"{yr_t}->{yr_t1}"] = {
            "split": split_label,
            "matched_students": int(n_matched),
            "excluded_null_inde_t": n_missing_inde_t,
            "excluded_null_inde_t1": n_missing_inde_t1,
            "valid_labeled_rows": int(len(gold_chunk)),
            "positive_count": pos_cnt,
            "positive_rate": round(pos_cnt / max(len(gold_chunk), 1), 4),
        }

    gold_df = pd.concat(frames, ignore_index=True)
    gold_df = add_engineered_features(gold_df)

    # Strict Gold Quality + Leakage + Cross-Layer Reconciliation assertions
    report = QualityReport(layer="gold")
    report.add(check_non_empty(gold_df, layer="gold", min_rows=1800))
    report.add(
        check_required_columns(
            gold_df,
            layer="gold",
            required_columns=["student_uid", "ano_t", "ano_t1", "split", TARGET_COL] + ALL_MODEL_FEATURES,
        )
    )
    report.add(check_unique_key(gold_df, layer="gold", key_columns=["student_uid", "ano_t"]))
    report.add(
        check_no_nulls(
            gold_df,
            layer="gold",
            columns=["student_uid", "ano_t", "ano_t1", "split", "inde_t", "inde_t1", TARGET_COL],
        )
    )
    report.add(check_numeric_range(gold_df, layer="gold", column="inde_t", min_val=0.0, max_val=10.0))
    report.add(check_numeric_range(gold_df, layer="gold", column="inde_t1", min_val=0.0, max_val=10.0))
    report.add(check_binary_target_integrity(gold_df, layer="gold", target_col=TARGET_COL))
    report.add(check_zero_leakage_columns(ALL_MODEL_FEATURES, layer="gold_features"))
    report.add(
        check_layer_consistency(
            bronze_total_rows=bronze_total_rows,
            silver_df=silver_df,
            gold_df=gold_df,
            dedup_removed_rows=dedup_removed_rows,
        )
    )
    report.assert_passed()

    gold_target = save_dataframe(
        gold_df,
        GOLD_TABLE,
        paths.local_lakehouse_dir / "gold_student_transitions.parquet",
        spark=spark,
    )
    audit["gold_total_rows"] = int(len(gold_df))
    audit["dev_rows"] = int((gold_df["split"] == "dev").sum())
    audit["oot_test_rows"] = int((gold_df["split"] == "oot_test").sum())
    audit["persisted_target"] = gold_target

    (paths.artifacts_dir / "gold_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report.save_json(paths.artifacts_dir / "quality_report_gold.json")
    return gold_df, audit, report
