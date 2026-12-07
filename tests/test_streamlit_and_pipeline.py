"""Integration tests for telemetry parity, drift simulation consistency, PyFunc serving, fail-closed gate, and Streamlit UI."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PathConfig, QualityGateConfig, RAW_INPUT_FEATURES
from src.features import FeatureEngineeringTransformer, add_engineered_features
from src.monitoring import (
    InferenceLogRecord,
    MONITORED_CATEGORICAL_FEATURES,
    MONITORED_DRIFT_FEATURES,
    evaluate_batch_drift,
    run_drift_simulation,
)
from src.predict import get_synthetic_demo_payloads
from src.quality import QualityCheckResult, QualityReport
from src.serving_model import PassosMagicosServingModel, coerce_raw_input_dataframe
from src.train import build_preprocessor, run_training_pipeline


def test_inference_log_schema_matches_all_monitored_drift_features() -> None:
    """CRIT-05 invariant: InferenceLogRecord MUST persist 100% of monitored numeric + categorical features."""
    log_fields = {f.name for f in fields(InferenceLogRecord)}
    missing_num = [c for c in MONITORED_DRIFT_FEATURES if c not in log_fields]
    missing_cat = [c for c in MONITORED_CATEGORICAL_FEATURES if c not in log_fields]
    assert missing_num == [], f"Missing numeric drift features in InferenceLogRecord: {missing_num}"
    assert missing_cat == [], f"Missing categorical drift features in InferenceLogRecord: {missing_cat}"


def test_evaluate_batch_drift_flags_missing_columns_and_categorical_drift() -> None:
    rng = np.random.default_rng(11)
    ref = pd.DataFrame(
        {
            "inde_t": rng.normal(7.2, 0.8, size=200).clip(0, 10),
            "ida_t": rng.normal(6.5, 1.0, size=200).clip(0, 10),
            "tipo_instituicao_t": ["Publica"] * 170 + ["Privada_Bolsa_Parceria"] * 30,
        }
    )
    cur_missing = ref[["inde_t", "tipo_instituicao_t"]].copy()

    with pytest.raises(ValueError, match="Colunas monitoradas ausentes"):
        evaluate_batch_drift(
            ref,
            cur_missing,
            batch_name="missing_col",
            monitored_features=["inde_t", "ida_t"],
            monitored_categorical_features=["tipo_instituicao_t"],
            strict_schema=True,
        )

    with pytest.warns(UserWarning, match="Colunas monitoradas ausentes"):
        rep_warn = evaluate_batch_drift(
            ref,
            cur_missing,
            batch_name="missing_col_warn",
            monitored_features=["inde_t", "ida_t"],
            monitored_categorical_features=["tipo_instituicao_t"],
            strict_schema=False,
        )
    assert rep_warn["missing_monitored_features"] == ["ida_t"]
    assert rep_warn["overall_status"] != "STABLE"

    # Categorical shift detection (MED-03)
    cur_cat_shift = ref.copy()
    cur_cat_shift["tipo_instituicao_t"] = ["Privada_Outros"] * 120 + ["Publica"] * 80
    rep_cat = evaluate_batch_drift(
        ref,
        cur_cat_shift,
        batch_name="cat_shift",
        monitored_features=["inde_t", "ida_t"],
        monitored_categorical_features=["tipo_instituicao_t"],
        strict_schema=True,
    )
    assert rep_cat["overall_status"] == "CRITICAL_DRIFT"
    assert "tipo_instituicao_t" in rep_cat["severe_features"]
    assert rep_cat["categorical_features"][0]["unseen_share"] == pytest.approx(0.60)


def test_run_drift_simulation_recomputes_engineered_features_and_uses_oof_scores(tmp_path: Path) -> None:
    """CRIT-04 & MED-03 invariant: perturbed batches have consistent derived features & use Dev OOF scores."""
    demos = get_synthetic_demo_payloads()
    rng = np.random.default_rng(123)
    rows = []
    for i in range(120):
        base = dict(demos[["valid_high_risk", "valid_watch", "valid_stable"][i % 3]])
        base["inde_t"] = float(np.clip(base["inde_t"] + rng.normal(0, 0.3), 0.0, 10.0))
        base["ida_t"] = float(np.clip(base["ida_t"] + rng.normal(0, 0.3), 0.0, 10.0))
        base["ieg_t"] = float(np.clip(base["ieg_t"] + rng.normal(0, 0.3), 0.0, 10.0))
        rows.append(base)

    ref_df = add_engineered_features(pd.DataFrame(rows))
    ref_df["oof_risk_score"] = rng.uniform(0.05, 0.85, size=len(ref_df))
    oot_df = add_engineered_features(pd.DataFrame(rows[:60]))

    scored_frames = []

    def _checking_score_fn(df: pd.DataFrame) -> np.ndarray:
        scored_frames.append(df.copy())
        # Verify em_quartzo_t matches inde_t <= 6.0 on 100% of rows!
        expected_q = (df["inde_t"] <= 6.0).astype(float).to_numpy()
        np.testing.assert_array_equal(df["em_quartzo_t"].to_numpy(), expected_q)
        return np.clip(1.0 - df["inde_t"].to_numpy() / 10.0, 0.01, 0.99)

    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    bundle = run_drift_simulation(ref_df, oot_df, score_fn=_checking_score_fn, path_config=cfg)
    assert bundle["ref_scores_source"] == "reference_parquet_dev_oof"
    assert bundle["engineered_features_recomputed"] is True
    assert bundle["simulated_drifted_batch"]["overall_status"] == "CRITICAL_DRIFT"
    assert len(scored_frames) == 3  # healthy, oot, drifted (ref used OOF directly!)


def test_pyfunc_serving_model_accepts_raw_19_cols_and_blocks_invalid_rest_payload() -> None:
    """ALTO-07 invariant: registered PyFunc model validates & engineers raw inputs internally."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    demos = get_synthetic_demo_payloads()
    rows = [demos["valid_high_risk"], demos["valid_watch"], demos["valid_stable"]] * 5
    X_raw = coerce_raw_input_dataframe(pd.DataFrame(rows))
    y = np.array([1, 0, 0] * 5)

    pipe = Pipeline(
        [
            ("fe", FeatureEngineeringTransformer()),
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    pipe.fit(X_raw, y)
    pyfunc_model = PassosMagicosServingModel(pipeline=pipe, frozen_threshold=0.25)

    # Valid raw 19-col DataFrame scores cleanly
    preds = pyfunc_model.predict(None, X_raw.head(3))
    assert preds.shape == (3, 2)
    assert np.allclose(preds.sum(axis=1), 1.0)

    # Invalid payload with PII extra column MUST be rejected directly by PyFunc model
    bad_df = X_raw.head(1).copy()
    bad_df["nome"] = "Aluno-PII"
    with pytest.raises(ValueError, match="rejected by StudentCycleInput contract"):
        pyfunc_model.predict(None, bad_df)

    # Invalid out-of-range value MUST be rejected directly by PyFunc model
    bad_range = X_raw.head(1).copy()
    bad_range["inde_t"] = 14.5
    with pytest.raises(ValueError, match="rejected by StudentCycleInput contract"):
        pyfunc_model.predict(None, bad_range)


def test_run_training_pipeline_is_fail_closed_when_gate_rejects(tmp_path: Path) -> None:
    """CRIT-06 invariant: rejected Quality Gate MUST NOT touch OOT or write champion_model.joblib."""
    demos = get_synthetic_demo_payloads()
    rng = np.random.default_rng(77)
    records = []
    for i in range(100):
        base = dict(demos[["valid_high_risk", "valid_watch", "valid_stable"][i % 3]])
        base["student_uid"] = f"u_{i % 60}"
        base["ano_t"] = 2022 if i < 40 else (2023 if i < 80 else 2024)
        base["ano_t1"] = base["ano_t"] + 1
        base["split"] = "dev" if i < 80 else "oot_test"
        base["inde_t"] = float(np.clip(base["inde_t"] + rng.normal(0, 0.5), 1.0, 9.5))
        base["risco_acompanhamento_t1"] = 1 if base["inde_t"] < 6.5 else 0
        base["eh_casa_magica_t1"] = 0
        records.append(base)

    gold_df = add_engineered_features(pd.DataFrame(records))
    dq_rep = QualityReport(layer="gold")
    dq_rep.add(QualityCheckResult("ok", "gold", True, len(gold_df), ">= 50"))

    cfg = PathConfig(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        local_lakehouse_dir=tmp_path / "artifacts" / "local_lakehouse",
        mlflow_tracking_dir=tmp_path / "mlruns",
    )
    impossible_gate = QualityGateConfig(
        gate_version="test_impossible_gate",
        min_roc_auc=0.9999,
        use_prevalence_normalized_pr_auc=True,
        min_pr_auc_lift_over_prevalence=1.10,
        min_pr_auc_gain_over_baseline=0.0,
    )
    summary = run_training_pipeline(
        gold_df=gold_df,
        gold_quality_report=dq_rep,
        path_config=cfg,
        gate_config=impossible_gate,
        experiment_name="test-fail-closed-gate",
    )
    assert summary["quality_gate"]["approved"] is False
    assert summary["oot_evaluated"] is False
    assert summary["oot_test_metrics_2024_2025"] is None
    assert not (cfg.artifacts_dir / "champion_model.joblib").exists()


def test_streamlit_app_renders_cleanly_and_exposes_all_controls() -> None:
    """ALTO-08 & MED-07: Verify Streamlit AppTest executes cleanly with explicit ing_t/num_av_t/pedra_anterior_t."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit app raised unexpected exception: {at.exception}"

    # Verify explicit widgets for previously hidden fields (ing_t checkbox, num_av_t number_input, pedra_anterior_t selectbox)
    checkbox_labels = [cb.label for cb in at.checkbox]
    assert any("Inglês" in lbl for lbl in checkbox_labels)
    assert any("IPP" in lbl for lbl in checkbox_labels)
    num_labels = [ni.label for ni in at.number_input]
    assert any("avaliações" in lbl.lower() for lbl in num_labels)
    sel_labels = [sb.label for sb in at.selectbox]
    assert any("Pedra no ciclo anterior" in lbl for lbl in sel_labels)
