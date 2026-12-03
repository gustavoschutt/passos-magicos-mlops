"""Unit tests for the a priori Quality Gate (v1 legacy & v2 ADR-002) and threshold selection."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import GATE_V1_LEGACY_CONFIG, GATE_V2_ADR002_CONFIG, QualityGateConfig
from src.quality import QualityCheckResult, QualityReport, evaluate_model_quality_gate
from src.train import optimize_cost_threshold


def _passing_dq_report() -> QualityReport:
    rep = QualityReport(layer="gold")
    rep.add(QualityCheckResult("non_empty", "gold", True, 2001, ">= 1800"))
    return rep


def test_quality_gate_v2_approves_valid_candidate() -> None:
    decision = evaluate_model_quality_gate(
        candidate_name="candidate_hgb_reg",
        candidate_cv_metrics={
            "cv_pr_auc": 0.4606,
            "cv_roc_auc": 0.7500,
            "cv_recall": 0.7509,
            "cv_brier": 0.1535,
        },
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics={"cv_pr_auc": 0.3628},
        data_quality_report=_passing_dq_report(),
        config=GATE_V2_ADR002_CONFIG,
        dev_prevalence=0.2316,
    )
    assert decision.approved is True
    assert decision.checks["min_pr_auc_prevalence_lift"]["passed"] is True
    assert decision.checks["pr_auc_gain_over_baseline"]["passed"] is True


def test_quality_gate_v1_blocks_below_absolute_050() -> None:
    decision = evaluate_model_quality_gate(
        candidate_name="candidate_hgb_reg",
        candidate_cv_metrics={
            "cv_pr_auc": 0.4606,
            "cv_roc_auc": 0.7500,
            "cv_recall": 0.7509,
            "cv_brier": 0.1535,
        },
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics={"cv_pr_auc": 0.3628},
        data_quality_report=_passing_dq_report(),
        config=GATE_V1_LEGACY_CONFIG,
        dev_prevalence=0.2316,
    )
    assert decision.approved is False
    assert decision.checks["min_pr_auc"]["passed"] is False


def test_quality_gate_v2_blocks_insufficient_gain_over_baseline() -> None:
    decision = evaluate_model_quality_gate(
        candidate_name="candidate_weak",
        candidate_cv_metrics={
            "cv_pr_auc": 0.4500,
            "cv_roc_auc": 0.7500,
            "cv_recall": 0.7000,
            "cv_brier": 0.1500,
        },
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics={"cv_pr_auc": 0.4200},  # gain +0.03 < +0.05
        data_quality_report=_passing_dq_report(),
        config=GATE_V2_ADR002_CONFIG,
        dev_prevalence=0.2316,
    )
    assert decision.approved is False
    assert decision.checks["pr_auc_gain_over_baseline"]["passed"] is False


def test_quality_gate_v2_requires_prevalence() -> None:
    with pytest.raises(ValueError, match="dev_prevalence"):
        evaluate_model_quality_gate(
            candidate_name="candidate_hgb_reg",
            candidate_cv_metrics={
                "cv_pr_auc": 0.46,
                "cv_roc_auc": 0.75,
                "cv_recall": 0.70,
                "cv_brier": 0.15,
            },
            baseline_name="baseline_heuristic_inde",
            baseline_cv_metrics={"cv_pr_auc": 0.36},
            data_quality_report=_passing_dq_report(),
            config=GATE_V2_ADR002_CONFIG,
            dev_prevalence=None,
        )


def test_quality_gate_blocks_low_recall_or_poor_calibration() -> None:
    decision = evaluate_model_quality_gate(
        candidate_name="candidate_uncalibrated",
        candidate_cv_metrics={
            "cv_pr_auc": 0.65,
            "cv_roc_auc": 0.80,
            "cv_recall": 0.50,  # < 0.65
            "cv_brier": 0.25,   # > 0.22
        },
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics={"cv_pr_auc": 0.55},
        data_quality_report=_passing_dq_report(),
        config=GATE_V2_ADR002_CONFIG,
        dev_prevalence=0.2316,
    )
    assert decision.approved is False
    assert decision.checks["min_recall"]["passed"] is False
    assert decision.checks["max_brier_score"]["passed"] is False


def test_quality_gate_blocks_when_zero_data_quality_checks_ran() -> None:
    empty_dq = QualityReport(layer="gold")
    decision = evaluate_model_quality_gate(
        candidate_name="candidate_good",
        candidate_cv_metrics={
            "cv_pr_auc": 0.65,
            "cv_roc_auc": 0.82,
            "cv_recall": 0.75,
            "cv_brier": 0.14,
        },
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics={"cv_pr_auc": 0.55},
        data_quality_report=empty_dq,
        config=GATE_V2_ADR002_CONFIG,
        dev_prevalence=0.2316,
    )
    assert decision.approved is False
    assert decision.checks["data_quality_executed"]["passed"] is False


def test_optimize_cost_threshold_respects_min_recall() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 150 + [1] * 50)
    y_prob = np.concatenate(
        [rng.uniform(0.05, 0.45, size=150), rng.uniform(0.35, 0.90, size=50)]
    )
    thr, sweep = optimize_cost_threshold(y_true, y_prob, QualityGateConfig())
    assert 0.10 <= thr <= 0.80
    chosen = sweep[sweep["threshold"] == thr].iloc[0]
    assert chosen["recall"] >= 0.65
