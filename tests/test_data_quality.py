"""Unit tests for data cleaning, harmonization, leakage prevention, and anti-false-SUCCESS quality checks."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_MODEL_FEATURES, is_databricks
from src.data import (
    _clamp_indicator_rounding,
    _clean_idade_series,
    _clean_numeric_series,
    _parse_phase_row,
    save_dataframe,
)
from src.features import add_engineered_features, compute_official_target
from src.quality import (
    QualityCheckResult,
    QualityReport,
    check_layer_consistency,
    check_zero_leakage_columns,
)


def test_clean_idade_fixes_excel_1900_date_bug() -> None:
    s = pd.Series([12, pd.Timestamp("1900-01-14"), dt.datetime(1900, 1, 9), None, "15"])
    cleaned, fixed_cnt = _clean_idade_series(s)
    assert fixed_cnt == 2
    assert cleaned.iloc[0] == 12.0
    assert cleaned.iloc[1] == 14.0
    assert cleaned.iloc[2] == 9.0
    assert np.isnan(cleaned.iloc[3])
    assert cleaned.iloc[4] == 15.0


def test_clean_numeric_series_handles_excel_errors_and_incluir() -> None:
    s = pd.Series(["7.5", "INCLUIR", "#DIV/0!", "#N/A", None, 8.2])
    cleaned = _clean_numeric_series(s)
    assert cleaned.iloc[0] == pytest.approx(7.5)
    assert np.isnan(cleaned.iloc[1])
    assert np.isnan(cleaned.iloc[2])
    assert np.isnan(cleaned.iloc[3])
    assert np.isnan(cleaned.iloc[4])
    assert cleaned.iloc[5] == pytest.approx(8.2)


def test_clamp_indicator_rounding_only_fixes_tiny_overflow() -> None:
    s = pd.Series([9.5, 10.01, 10.002, 11.5, -0.2])
    clamped, cnt = _clamp_indicator_rounding(s, upper_tolerance=10.05)
    assert cnt == 2
    assert clamped.iloc[1] == 10.0
    assert clamped.iloc[2] == 10.0
    # True out-of-range corruption MUST remain unclipped so quality checks catch it
    assert clamped.iloc[3] == 11.5
    assert clamped.iloc[4] == -0.2


def test_phase_harmonization_handles_2025_restructuring_and_casa_magica() -> None:
    assert _parse_phase_row("7E", 2024) == (11.0, 1, 0)
    assert _parse_phase_row("11A", 2025) == (11.0, 1, 0)
    assert _parse_phase_row("FASE 8", 2023) == (12.0, 0, 1)
    assert _parse_phase_row("9", 2024) == (13.0, 0, 1)
    assert _parse_phase_row("ALFA", 2025) == (0.0, 0, 0)
    assert _parse_phase_row("10M", 2025) == (10.0, 0, 0)


def test_compute_official_target_boundary_cases() -> None:
    inde_t = pd.Series([6.5, 5.5, 7.2, 6.8, 8.5, 6.5, 7.4])
    inde_t1 = pd.Series([5.99, 6.4, 6.85, 6.6, 7.1, 6.0, 7.0])
    # Row 0: 5.99 <= 6.0 -> 1 (Quartzo)
    # Row 1: 6.4 in (6,7] and delta=+0.9 -> 0 (improved!)
    # Row 2: 6.85 <= 7.0 and delta=-0.35 <= -0.3 -> 1 (relevant drop in Ágata)
    # Row 3: 6.6 <= 7.0 and delta=-0.2 > -0.3 -> 0
    # Row 4: 7.1 > 7.0 despite delta=-1.4 -> 0 (still Ametista)
    # Row 5: 6.0 <= 6.0 -> 1 (PEDE 2025 boundary: Quartzo <= 6.0)
    # Row 6: 7.0 <= 7.0 and delta=-0.4 <= -0.3 -> 1 (PEDE 2025 boundary: Ágata <= 7.0)
    y = compute_official_target(inde_t, inde_t1)
    assert y.tolist() == [1, 0, 1, 0, 0, 1, 1]


def test_compute_official_target_refuses_nan_collapse() -> None:
    with pytest.raises(ValueError, match="valores nulos"):
        compute_official_target(pd.Series([7.0, np.nan]), pd.Series([6.5, 5.0]))
    with pytest.raises(ValueError, match="valores nulos"):
        compute_official_target(pd.Series([7.0, 6.5]), pd.Series([6.5, np.nan]))


def test_quality_report_refuses_zero_checks_false_success() -> None:
    empty_report = QualityReport(layer="test_empty")
    assert empty_report.passed is False
    with pytest.raises(RuntimeError, match="Zero quality checks executed"):
        empty_report.assert_passed()


def test_quality_report_fails_loudly_on_failed_check() -> None:
    rep = QualityReport(layer="test_fail")
    rep.add(QualityCheckResult("ok_check", "test_fail", True, 10, ">= 1"))
    rep.add(QualityCheckResult("bad_check", "test_fail", False, 5, "== 0"))
    assert rep.passed is False
    with pytest.raises(ValueError, match="bad_check"):
        rep.assert_passed()


def test_zero_leakage_check_passes_official_features_and_blocks_violations() -> None:
    ok = check_zero_leakage_columns(ALL_MODEL_FEATURES)
    assert ok.passed is True

    bad_future = check_zero_leakage_columns(ALL_MODEL_FEATURES + ["inde_t1"])
    assert bad_future.passed is False

    bad_pii = check_zero_leakage_columns(ALL_MODEL_FEATURES + ["avaliador1", "ra"])
    assert bad_pii.passed is False

    bad_post = check_zero_leakage_columns(ALL_MODEL_FEATURES + ["atingiu_pv"])
    assert bad_post.passed is False


def test_cross_layer_consistency_check() -> None:
    silver = pd.DataFrame({"student_uid": ["u1", "u2", "u3", "u4"]})
    gold_ok = pd.DataFrame({"student_uid": ["u1", "u2"]})
    res_ok = check_layer_consistency(
        bronze_total_rows=5, silver_df=silver, gold_df=gold_ok, dedup_removed_rows=1
    )
    assert res_ok.passed is True

    gold_orphan = pd.DataFrame({"student_uid": ["u1", "u_orphan"]})
    res_bad = check_layer_consistency(
        bronze_total_rows=5, silver_df=silver, gold_df=gold_orphan, dedup_removed_rows=1
    )
    assert res_bad.passed is False


def test_add_engineered_features_parity() -> None:
    df = pd.DataFrame(
        [
            {
                "inde_t": 6.4,
                "ian_t": 5.0,
                "ida_t": 5.5,
                "ieg_t": 8.0,
                "iaa_t": 9.0,
                "ips_t": 7.0,
                "ipp_t": 5.8,
                "ipv_t": 6.8,
                "defasagem_t": -1.0,
                "idade_t": 13.0,
                "tempo_passos_t": 2.0,
                "fase_ord_t": 6.0,
                "mat_t": 5.0,
                "por_t": 6.0,
                "ing_t": np.nan,
                "num_av_t": 3.0,
                "genero_t": "Feminino",
                "tipo_instituicao_t": "Publica",
                "pedra_anterior_t": "Ametista",
            }
        ]
    )
    out = add_engineered_features(df)
    for col in ALL_MODEL_FEATURES:
        assert col in out.columns
    # Collinear exact duplicates & zero-variance feature are intentionally excluded
    for excluded in ("dist_quartzo_t", "dist_ametista_t", "media_notas_t", "eh_casa_magica_t"):
        assert excluded not in ALL_MODEL_FEATURES
    assert out["tem_nota_ingles_t"].iloc[0] == 0.0
    assert out["abaixo_ametista_t"].iloc[0] == 1.0
    assert out["em_quartzo_t"].iloc[0] == 0.0
    # ian_t=5.0, ida_t=5.5, ipp_t=5.8 are all <= 6.0 (ipp_t included!)
    assert out["count_ind_below_6_t"].iloc[0] == 3.0
    assert out["prop_ind_obs_below_6_t"].iloc[0] == pytest.approx(3.0 / 7.0)
    # Pedra atual=Ágata (2.0) - Pedra anterior=Ametista (3.0) = -1.0
    assert out["pedra_anterior_ord_t"].iloc[0] == 3.0
    assert out["delta_pedra_anterior_t"].iloc[0] == -1.0
    assert out["tem_historico_pedra_t"].iloc[0] == 1.0
    assert out["fase_grupo_t"].iloc[0] == "F5_a_F7"


def test_razao_ida_ieg_preserves_nan_when_ieg_missing() -> None:
    df = pd.DataFrame(
        [
            {
                "inde_t": 6.4,
                "ian_t": 5.0,
                "ida_t": 5.5,
                "ieg_t": np.nan,
                "iaa_t": 9.0,
                "ips_t": 7.0,
                "ipp_t": np.nan,
                "ipv_t": 6.8,
                "defasagem_t": -1.0,
                "idade_t": 13.0,
                "tempo_passos_t": 2.0,
                "fase_ord_t": 6.0,
                "mat_t": 5.0,
                "por_t": 6.0,
                "ing_t": np.nan,
                "num_av_t": 3.0,
                "genero_t": "Feminino",
                "tipo_instituicao_t": "Publica",
                "pedra_anterior_t": None,
            }
        ]
    )
    out = add_engineered_features(df)
    assert np.isnan(out["razao_ida_ieg_t"].iloc[0])
    # 5 observed indicators (ieg_t and ipp_t missing), 2 below 6.0 -> 2/5 = 0.4
    assert out["prop_ind_obs_below_6_t"].iloc[0] == pytest.approx(2.0 / 5.0)
    assert out["tem_historico_pedra_t"].iloc[0] == 0.0


def test_longitudinal_monotonicity_check() -> None:
    from src.quality import check_longitudinal_monotonicity

    ok_df = pd.DataFrame(
        {"student_uid": ["u1", "u1", "u2", "u2"], "ano": [2022, 2023, 2022, 2023], "tempo_passos": [1.0, 2.0, 0.0, 1.0]}
    )
    bad_df = pd.DataFrame(
        {"student_uid": ["u1", "u1"], "ano": [2023, 2024], "tempo_passos": [4.0, 3.0]}
    )
    assert check_longitudinal_monotonicity(ok_df, "silver", "student_uid", "ano", "tempo_passos").passed is True
    assert check_longitudinal_monotonicity(bad_df, "silver", "student_uid", "ano", "tempo_passos").passed is False


def test_phase_harmonization_captures_turma_7e_in_pede2023() -> None:
    assert _parse_phase_row("FASE 7", 2023, "7E") == (11.0, 1, 0)
    assert _parse_phase_row("FASE 7", 2023, "7A") == (10.0, 0, 0)
    assert _parse_phase_row("FASE 7", 2023, None) == (10.0, 0, 0)
    assert _parse_phase_row("FASE 7", 2023, float("nan")) == (10.0, 0, 0)


def test_is_databricks_env_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        "DATABRICKS_RUNTIME_VERSION",
        "DATABRICKS_SERVERLESS_COMPUTE_ID",
        "SPARK_CONNECT_MODE_ENABLED",
        "IS_SERVERLESS",
        "DB_IS_DRIVER",
    ):
        monkeypatch.delenv(k, raising=False)
    assert is_databricks() is False

    monkeypatch.setenv("SPARK_CONNECT_MODE_ENABLED", "0")
    monkeypatch.setenv("IS_SERVERLESS", "false")
    assert is_databricks() is False

    monkeypatch.setenv("DATABRICKS_SERVERLESS_COMPUTE_ID", "serverless-xyz")
    assert is_databricks() is True


def test_save_dataframe_spark_sanitizes_mixed_object_and_nulls(tmp_path) -> None:
    captured = {}

    class _DummyWriter:
        def format(self, fmt: str):
            captured["format"] = fmt
            return self

        def mode(self, m: str):
            captured["mode"] = m
            return self

        def option(self, k: str, v: str):
            captured.setdefault("options", {})[k] = v
            return self

        def saveAsTable(self, tbl: str):
            captured["table"] = tbl

    class _DummySDF:
        write = _DummyWriter()

    class _DummySpark:
        def sql(self, q: str):
            captured["sql"] = q

        def createDataFrame(self, data, schema=None):
            captured["data"] = data
            captured["schema"] = schema
            return _DummySDF()

    df = pd.DataFrame(
        {
            "ano": [2023, 2024, 2025],
            "pedra": ["Quartzo", np.nan, None],
            "all_null_obj": [None, np.nan, None],
            "inde": [5.8, np.nan, 7.4],
        }
    )
    ret = save_dataframe(
        df,
        "workspace.passos_magicos.silver_test",
        tmp_path / "unused.parquet",
        spark=_DummySpark(),
    )
    assert ret == "workspace.passos_magicos.silver_test"
    assert "CREATE SCHEMA IF NOT EXISTS" in captured["sql"]
    assert [r["pedra"] for r in captured["data"]] == ["Quartzo", None, None]
    assert [r["all_null_obj"] for r in captured["data"]] == [None, None, None]
    assert [r["inde"] for r in captured["data"]] == [5.8, None, 7.4]
    assert captured["options"]["overwriteSchema"] == "true"
