"""Unit and integration tests for drift monitoring (PSI/KS), inference logs, and Registry gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PathConfig
from src.monitoring import (
    InferenceLogRecord,
    compute_psi,
    evaluate_batch_drift,
    load_inference_logs,
    persist_inference_logs,
)
from src.predict import (
    PassosMagicosPredictor,
    classify_priority_tier,
    explain_individual_signals,
    get_synthetic_demo_payloads,
    register_champion_model,
)


def test_psi_stable_vs_drifted_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(7.2, 0.9, size=1000)
    healthy = rng.normal(7.2, 0.9, size=500)
    drifted = rng.normal(5.5, 1.0, size=500)

    psi_healthy = compute_psi(ref, healthy)
    psi_drifted = compute_psi(ref, drifted)

    assert psi_healthy < 0.10
    assert psi_drifted >= 0.25


def test_evaluate_batch_drift_flags_critical_shift_and_missingness() -> None:
    rng = np.random.default_rng(7)
    ref = pd.DataFrame(
        {
            "inde_t": rng.normal(7.3, 0.8, size=400).clip(0, 10),
            "ida_t": rng.normal(6.5, 1.2, size=400).clip(0, 10),
            "ieg_t": rng.normal(8.2, 1.0, size=400).clip(0, 10),
            "ipp_t": rng.normal(7.5, 0.8, size=400).clip(0, 10),
        }
    )
    healthy = ref.sample(n=250, replace=True, random_state=1).copy()
    drifted = ref.sample(n=250, replace=True, random_state=2).copy()
    drifted["inde_t"] = (drifted["inde_t"] - 1.6).clip(0, 10)
    drifted["ida_t"] = (drifted["ida_t"] - 2.0).clip(0, 10)
    drifted.iloc[:80, drifted.columns.get_loc("ipp_t")] = np.nan

    rep_ok = evaluate_batch_drift(ref, healthy, batch_name="healthy", monitored_features=["inde_t", "ida_t", "ieg_t", "ipp_t"])
    rep_bad = evaluate_batch_drift(ref, drifted, batch_name="drifted", monitored_features=["inde_t", "ida_t", "ieg_t", "ipp_t"])

    assert rep_ok["overall_status"] == "STABLE"
    assert rep_bad["overall_status"] == "CRITICAL_DRIFT"
    assert "inde_t" in rep_bad["severe_features"]
    assert "ipp_t" in rep_bad["severe_features"]


def test_persist_and_load_inference_logs_zero_pii(tmp_path: Path) -> None:
    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    rec = InferenceLogRecord(
        request_id="req-123",
        timestamp_utc="2026-12-02T12:00:00+00:00",
        model_name="passos_magicos_risco_t1",
        model_version="1",
        model_alias="champion",
        inference_backend="mlflow_registry_pyfunc",
        status="ok",
        latency_ms=12.5,
        risk_probability=0.42,
        flagged_for_triage=True,
        priority_tier="Alta Prioridade",
        inde_t=5.5,
    )
    target = persist_inference_logs([rec], path_config=cfg)
    assert Path(target).is_file()
    loaded = load_inference_logs(path_config=cfg)
    assert len(loaded) == 1
    assert loaded["request_id"].iloc[0] == "req-123"
    # Verify zero PII columns exist in log schema
    for pii_col in ("nome", "ra", "data_de_nasc", "avaliador1"):
        assert pii_col not in loaded.columns


def test_register_champion_refuses_unapproved_quality_gate(tmp_path: Path) -> None:
    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    blocked_summary = {
        "champion_model_name": "candidate_weak",
        "champion_run_id": "fake-run-id",
        "frozen_threshold": 0.25,
        "quality_gate": {
            "approved": False,
            "reasons": ["FAILED min_pr_auc_prevalence_lift"],
        },
    }
    with pytest.raises(PermissionError, match="BLOQUEADA PELO QUALITY GATE"):
        register_champion_model(blocked_summary, path_config=cfg)


def test_priority_tier_mapping() -> None:
    assert classify_priority_tier(0.60, 0.24, 0.39, 0.14)["priority_tier"] == "Alta Prioridade"
    assert classify_priority_tier(0.30, 0.24, 0.39, 0.14)["priority_tier"] == "Acompanhamento Prioritário"
    assert classify_priority_tier(0.18, 0.24, 0.39, 0.14)["priority_tier"] == "Atenção Preventiva"
    assert classify_priority_tier(0.05, 0.24, 0.39, 0.14)["priority_tier"] == "Monitoramento Regular"


def test_persist_inference_logs_spark_handles_single_ok_and_error_records(tmp_path: Path) -> None:
    batches = []

    class _DummyWriter:
        def format(self, _fmt: str):
            return self

        def mode(self, _m: str):
            return self

        def option(self, _k: str, _v: str):
            return self

        def saveAsTable(self, _tbl: str):
            pass

    class _DummySDF:
        write = _DummyWriter()

    class _DummySpark:
        def sql(self, _q: str):
            pass

        def createDataFrame(self, data, schema=None):
            batches.append((data, schema))
            return _DummySDF()

    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    rec_ok = InferenceLogRecord(
        request_id="r-ok",
        timestamp_utc="2026-12-02T12:00:00+00:00",
        model_name="m",
        model_version="1",
        model_alias="champion",
        inference_backend="mlflow_registry_pyfunc",
        status="ok",
        latency_ms=10.2,
        risk_probability=0.52,
        flagged_for_triage=True,
        priority_tier="Alta Prioridade",
        inde_t=5.4,
    )
    rec_err = InferenceLogRecord(
        request_id="r-err",
        timestamp_utc="2026-12-02T12:00:01+00:00",
        model_name="m",
        model_version="1",
        model_alias="champion",
        inference_backend="mlflow_registry_pyfunc",
        status="validation_error",
        latency_ms=0.2,
        error_summary="1 validation error(s): inde_t",
    )
    spark_mock = _DummySpark()
    persist_inference_logs([rec_ok], path_config=cfg, spark=spark_mock)
    persist_inference_logs([rec_err], path_config=cfg, spark=spark_mock)
    assert len(batches) == 2
    assert batches[0][0][0]["error_summary"] is None
    assert batches[1][0][0]["risk_probability"] is None
    assert batches[1][0][0]["flagged_for_triage"] is None


def test_predictor_joblib_fallback_and_model_based_explainability(tmp_path: Path) -> None:
    import json
    import joblib
    from mlflow.exceptions import MlflowException
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from src.features import FeatureEngineeringTransformer
    from src.serving_model import coerce_raw_input_dataframe
    from src.train import build_preprocessor

    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    cfg.ensure_dirs()

    # Fit tiny skew-free pipeline on synthetic valid payloads so joblib bundle is genuine
    demos = get_synthetic_demo_payloads()
    rows = [demos["valid_high_risk"], demos["valid_watch"], demos["valid_stable"]] * 6
    X_fit = coerce_raw_input_dataframe(pd.DataFrame(rows))
    y_fit = np.array([1, 0, 0] * 6)

    pipe = Pipeline(
        [
            ("fe", FeatureEngineeringTransformer()),
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    pipe.fit(X_fit, y_fit)
    joblib.dump(pipe, cfg.artifacts_dir / "champion_model.joblib")

    ref_stats = {
        "numeric_features": {
            "inde_t": {"mean": 7.0, "std": 1.0, "median": 7.1},
            "ida_t": {"mean": 6.5, "std": 1.2, "median": 6.6},
            "ieg_t": {"mean": 8.0, "std": 1.0, "median": 8.2},
            "ips_t": {"mean": 6.9, "std": 1.0, "median": 6.89},
        },
        "categorical_features": {
            "genero_t": {"Feminino": 0.52, "Masculino": 0.48},
            "tipo_instituicao_t": {"Publica": 0.85, "Privada_Bolsa_Parceria": 0.15},
        },
    }
    (cfg.artifacts_dir / "reference_feature_stats.json").write_text(json.dumps(ref_stats), encoding="utf-8")

    # 1) Unapproved gate MUST refuse fallback
    bad_meta = {
        "champion_model_name": "logreg",
        "champion_run_id": "12345678abcd",
        "frozen_threshold": 0.24,
        "tier_high_risk_threshold": 0.39,
        "tier_watch_threshold": 0.14,
        "quality_gate_approved": False,
    }
    (cfg.artifacts_dir / "model_metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(MlflowException):
        PassosMagicosPredictor(path_config=cfg)

    # 2) Approved gate with no mlflow.db seamlessly uses local_joblib_bundle_fallback
    ok_meta = {**bad_meta, "quality_gate_approved": True}
    (cfg.artifacts_dir / "model_metadata.json").write_text(json.dumps(ok_meta), encoding="utf-8")
    pred = PassosMagicosPredictor(path_config=cfg)
    assert pred.inference_backend == "local_joblib_bundle_fallback"

    # Test with all optional inputs set to None
    minimal_valid = {
        **demos["valid_stable"],
        "ipp_t": None,
        "mat_t": None,
        "por_t": None,
        "ing_t": None,
        "num_av_t": None,
        "pedra_anterior_t": None,
    }
    res = pred.predict_single(minimal_valid, log_telemetry=True)
    assert res["status"] == "ok"
    assert res["inference_backend"] == "local_joblib_bundle_fallback"
    assert len(res["top_contributing_signals"]) > 0
    for sig in res["top_contributing_signals"]:
        assert sig["interpretation"] in ("aumenta_risco", "reduz_risco", "efeito_neutro")
        if sig["interpretation"] == "aumenta_risco":
            assert sig["delta_probability"] > 0.0
        elif sig["interpretation"] == "reduz_risco":
            assert sig["delta_probability"] < 0.0

    # Verify @model_validator error summary is NEVER truncated (MED-01)
    bad_res = pred.predict_single(demos["invalid_impossible_tenure"], log_telemetry=True)
    assert bad_res["status"] == "validation_error"
    assert bad_res["errors"][0]["field"] == "model_validator"
    logs = load_inference_logs(path_config=cfg)
    err_log = logs[logs["status"] == "validation_error"].iloc[-1]
    assert "model_validator" in err_log["error_summary"]
    assert not err_log["error_summary"].strip().endswith(":")
