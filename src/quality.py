"""Data Quality and Model Quality Gate validation framework.

Design invariants (anti-false-SUCCESS):
- Zero executed checks is ALWAYS treated as FAILURE (raises RuntimeError if asserted).
- No exception is ever swallowed silently.
- Every check produces structured, auditable evidence.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import FORBIDDEN_LEAKAGE_AND_PII_COLUMNS, QualityGateConfig


@dataclass
class QualityCheckResult:
    name: str
    layer: str
    passed: bool
    observed: Any
    expected: str
    details: str = ""


@dataclass
class QualityReport:
    layer: str
    checks: List[QualityCheckResult] = field(default_factory=list)

    @property
    def executed_count(self) -> int:
        return len(self.checks)

    @property
    def failed_count(self) -> int:
        return sum(1 for c in self.checks if not c.passed)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def passed(self) -> bool:
        # Never report SUCCESS on 0 executed checks!
        return self.executed_count > 0 and self.failed_count == 0

    def add(self, result: QualityCheckResult) -> None:
        self.checks.append(result)

    def assert_passed(self) -> None:
        if self.executed_count == 0:
            raise RuntimeError(
                f"[{self.layer}] Zero quality checks executed — refusing to report SUCCESS."
            )
        if self.failed_count > 0:
            failed_msgs = [
                f"  - {c.name}: observed={c.observed}, expected={c.expected} ({c.details})"
                for c in self.checks
                if not c.passed
            ]
            raise ValueError(
                f"[{self.layer}] Data quality failed ({self.failed_count}/{self.executed_count}):\n"
                + "\n".join(failed_msgs)
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "passed": self.passed,
            "executed_count": self.executed_count,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "checks": [asdict(c) for c in self.checks],
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


def check_non_empty(df: pd.DataFrame, layer: str, min_rows: int = 1) -> QualityCheckResult:
    n = len(df)
    return QualityCheckResult(
        name="non_empty_table",
        layer=layer,
        passed=n >= min_rows,
        observed=n,
        expected=f">= {min_rows} rows",
    )


def check_required_columns(
    df: pd.DataFrame, layer: str, required_columns: Sequence[str]
) -> QualityCheckResult:
    missing = [c for c in required_columns if c not in df.columns]
    return QualityCheckResult(
        name="required_columns_present",
        layer=layer,
        passed=len(missing) == 0,
        observed=f"{len(required_columns) - len(missing)}/{len(required_columns)}",
        expected="0 missing columns",
        details=f"missing={missing}" if missing else "all present",
    )


def check_no_nulls(
    df: pd.DataFrame, layer: str, columns: Sequence[str]
) -> QualityCheckResult:
    null_counts = {c: int(df[c].isna().sum()) for c in columns if c in df.columns}
    bad = {c: cnt for c, cnt in null_counts.items() if cnt > 0}
    missing_cols = [c for c in columns if c not in df.columns]
    passed = len(bad) == 0 and len(missing_cols) == 0
    return QualityCheckResult(
        name="no_nulls_in_critical_columns",
        layer=layer,
        passed=passed,
        observed=bad if bad else "0 nulls",
        expected="0 nulls in all critical columns",
        details=f"missing_cols={missing_cols}" if missing_cols else "",
    )


def check_unique_key(
    df: pd.DataFrame, layer: str, key_columns: Sequence[str]
) -> QualityCheckResult:
    dup_count = int(df.duplicated(subset=list(key_columns), keep=False).sum())
    return QualityCheckResult(
        name=f"unique_key_{'_'.join(key_columns)}",
        layer=layer,
        passed=dup_count == 0,
        observed=dup_count,
        expected="0 duplicate key rows",
    )


def check_max_duplicate_content(
    df: pd.DataFrame,
    layer: str,
    subset_columns: Sequence[str],
    max_duplicate_rows: int = 0,
    check_name: Optional[str] = None,
) -> QualityCheckResult:
    """Check duplicate content rows (e.g. identical student with two RAs) ignoring all-null keys."""
    valid = df.dropna(subset=list(subset_columns))
    dup_rows = int(valid.duplicated(subset=list(subset_columns), keep="first").sum())
    return QualityCheckResult(
        name=check_name or f"content_duplicates_{'_'.join(subset_columns)}",
        layer=layer,
        passed=dup_rows <= max_duplicate_rows,
        observed=dup_rows,
        expected=f"<= {max_duplicate_rows} duplicate content rows",
        details=f"checked_non_null_rows={len(valid)}",
    )


def check_longitudinal_monotonicity(
    df: pd.DataFrame,
    layer: str,
    entity_col: str,
    time_col: str,
    value_col: str,
    allow_equal: bool = True,
) -> QualityCheckResult:
    """Verify that a longitudinal variable (e.g., tempo_passos) never decreases across years for a student."""
    sub = df[[entity_col, time_col, value_col]].dropna().sort_values([entity_col, time_col])
    diffs = sub.groupby(entity_col)[value_col].diff()
    if allow_equal:
        regressions = int((diffs < 0).sum())
        expected_msg = "0 regressions (delta >= 0 across years)"
    else:
        regressions = int((diffs <= 0).sum())
        expected_msg = "0 non-increasing transitions (delta > 0 across years)"
    return QualityCheckResult(
        name=f"longitudinal_monotonicity_{value_col}",
        layer=layer,
        passed=regressions == 0,
        observed=regressions,
        expected=expected_msg,
    )


def check_numeric_range(
    df: pd.DataFrame,
    layer: str,
    column: str,
    min_val: float,
    max_val: float,
) -> QualityCheckResult:
    if column not in df.columns:
        return QualityCheckResult(
            name=f"range_{column}",
            layer=layer,
            passed=False,
            observed="column_missing",
            expected=f"[{min_val}, {max_val}]",
        )
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) == 0:
        return QualityCheckResult(
            name=f"range_{column}",
            layer=layer,
            passed=False,
            observed="all_null",
            expected=f"non-empty values in [{min_val}, {max_val}]",
        )
    out_of_bounds = int(((s < min_val) | (s > max_val)).sum())
    return QualityCheckResult(
        name=f"range_{column}",
        layer=layer,
        passed=out_of_bounds == 0,
        observed=f"min={s.min():.3f}, max={s.max():.3f}, out_of_bounds={out_of_bounds}",
        expected=f"all non-null values in [{min_val}, {max_val}]",
    )


def check_allowed_values(
    df: pd.DataFrame,
    layer: str,
    column: str,
    allowed: Iterable[Any],
    allow_null: bool = False,
) -> QualityCheckResult:
    allowed_set = set(allowed)
    s = df[column]
    invalid_null = int(s.isna().sum()) if not allow_null else 0
    observed_vals = set(s.dropna().unique().tolist())
    unexpected = sorted(str(v) for v in (observed_vals - allowed_set))
    passed = invalid_null == 0 and len(unexpected) == 0
    return QualityCheckResult(
        name=f"allowed_values_{column}",
        layer=layer,
        passed=passed,
        observed={"unexpected": unexpected, "invalid_nulls": invalid_null},
        expected=f"subset of {sorted(str(v) for v in allowed_set)}",
    )


def check_binary_target_integrity(
    df: pd.DataFrame,
    layer: str,
    target_col: str,
    min_prevalence: float = 0.05,
    max_prevalence: float = 0.70,
) -> QualityCheckResult:
    s = df[target_col]
    nulls = int(s.isna().sum())
    unique_vals = set(s.dropna().unique().tolist())
    valid_vals = unique_vals.issubset({0, 1}) and len(unique_vals) == 2
    prev = float(s.mean()) if nulls == 0 and len(s) > 0 else float("nan")
    in_range = (
        not np.isnan(prev)
        and min_prevalence <= prev <= max_prevalence
    )
    passed = nulls == 0 and valid_vals and in_range
    return QualityCheckResult(
        name=f"binary_target_integrity_{target_col}",
        layer=layer,
        passed=passed,
        observed=f"nulls={nulls}, values={sorted(unique_vals)}, prevalence={prev:.4f}",
        expected=f"0 nulls, values={{0,1}}, prevalence in [{min_prevalence}, {max_prevalence}]",
    )


def check_zero_leakage_columns(
    feature_columns: Sequence[str], layer: str = "gold_features"
) -> QualityCheckResult:
    lower_forbidden = {k.lower(): v for k, v in FORBIDDEN_LEAKAGE_AND_PII_COLUMNS.items()}
    violations = {}
    for col in feature_columns:
        c_low = col.lower()
        if c_low in lower_forbidden or c_low.endswith("_t1"):
            violations[col] = lower_forbidden.get(
                c_low, "Future cycle t+1 column forbidden as model feature"
            )
    return QualityCheckResult(
        name="zero_leakage_and_pii_features",
        layer=layer,
        passed=len(violations) == 0,
        observed=violations if violations else "0 forbidden columns",
        expected="0 forbidden/leakage/PII columns in feature matrix",
    )


def check_layer_consistency(
    bronze_total_rows: int,
    silver_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    dedup_removed_rows: int,
) -> QualityCheckResult:
    """Cross-layer reconciliation check (always executed in main pipeline)."""
    expected_silver = bronze_total_rows - dedup_removed_rows
    silver_ok = len(silver_df) == expected_silver
    gold_ok = 0 < len(gold_df) < len(silver_df)
    silver_uids = set(silver_df["student_uid"].unique())
    gold_uids = set(gold_df["student_uid"].unique())
    orphan_uids = len(gold_uids - silver_uids)
    passed = silver_ok and gold_ok and orphan_uids == 0
    return QualityCheckResult(
        name="cross_layer_bronze_silver_gold_consistency",
        layer="gold",
        passed=passed,
        observed={
            "bronze_rows": bronze_total_rows,
            "dedup_removed": dedup_removed_rows,
            "silver_rows": len(silver_df),
            "gold_rows": len(gold_df),
            "orphan_gold_uids": orphan_uids,
        },
        expected=f"silver_rows == {expected_silver}, 0 < gold_rows < silver_rows, orphan_uids == 0",
    )


@dataclass
class QualityGateDecision:
    gate_version: str
    approved: bool
    candidate_name: str
    baseline_name: str
    reasons: List[str]
    checks: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_model_quality_gate(
    candidate_name: str,
    candidate_cv_metrics: Dict[str, float],
    baseline_name: str,
    baseline_cv_metrics: Dict[str, float],
    data_quality_report: QualityReport,
    config: Optional[QualityGateConfig] = None,
    dev_prevalence: Optional[float] = None,
) -> QualityGateDecision:
    """Evaluate a candidate model against a priori Quality Gate criteria (Dev/Val CV only).

    If any criterion fails, promotion to @champion MUST be blocked.
    """
    cfg = config or QualityGateConfig()
    checks: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []

    cand_pr_auc = float(candidate_cv_metrics["cv_pr_auc"])
    base_pr_auc = float(baseline_cv_metrics["cv_pr_auc"])
    pr_gain = cand_pr_auc - base_pr_auc
    cand_roc_auc = float(candidate_cv_metrics["cv_roc_auc"])
    cand_recall = float(candidate_cv_metrics["cv_recall"])
    cand_brier = float(candidate_cv_metrics["cv_brier"])

    if cfg.use_prevalence_normalized_pr_auc:
        if dev_prevalence is None or dev_prevalence <= 0.0:
            raise ValueError(
                "dev_prevalence (> 0) é obrigatório quando use_prevalence_normalized_pr_auc=True."
            )
        min_pr_required = cfg.min_pr_auc_lift_over_prevalence * float(dev_prevalence)
        observed_lift = cand_pr_auc / float(dev_prevalence)
        pr_rule_name = "min_pr_auc_prevalence_lift"
        pr_rule_passed = cand_pr_auc >= min_pr_required
        pr_rule_observed = round(observed_lift, 4)
        pr_rule_threshold = (
            f">= {cfg.min_pr_auc_lift_over_prevalence:.2f}x prevalence "
            f"(PR-AUC >= {min_pr_required:.4f} for p={dev_prevalence:.4f}; observed PR-AUC={cand_pr_auc:.4f})"
        )
    else:
        pr_rule_name = "min_pr_auc"
        pr_rule_passed = cand_pr_auc >= cfg.min_pr_auc
        pr_rule_observed = cand_pr_auc
        pr_rule_threshold = f">= {cfg.min_pr_auc}"

    rules = [
        (pr_rule_name, pr_rule_passed, pr_rule_observed, pr_rule_threshold),
        (
            "pr_auc_gain_over_baseline",
            pr_gain >= cfg.min_pr_auc_gain_over_baseline,
            pr_gain,
            f">= +{cfg.min_pr_auc_gain_over_baseline} vs {baseline_name} ({base_pr_auc:.4f})",
        ),
        (
            "min_roc_auc",
            cand_roc_auc >= cfg.min_roc_auc,
            cand_roc_auc,
            f">= {cfg.min_roc_auc}",
        ),
        (
            "min_recall",
            cand_recall >= cfg.min_recall,
            cand_recall,
            f">= {cfg.min_recall}",
        ),
        (
            "max_brier_score",
            cand_brier <= cfg.max_brier_score,
            cand_brier,
            f"<= {cfg.max_brier_score}",
        ),
        (
            "data_quality_executed",
            data_quality_report.executed_count >= cfg.min_executed_data_quality_checks,
            data_quality_report.executed_count,
            f">= {cfg.min_executed_data_quality_checks} checks",
        ),
        (
            "data_quality_zero_failures",
            data_quality_report.failed_count <= cfg.max_failed_data_quality_checks,
            data_quality_report.failed_count,
            f"<= {cfg.max_failed_data_quality_checks} failures",
        ),
    ]

    for rule_name, passed, observed, threshold_desc in rules:
        checks[rule_name] = {
            "passed": bool(passed),
            "observed": round(observed, 6) if isinstance(observed, float) else observed,
            "threshold": threshold_desc,
        }
        if not passed:
            reasons.append(
                f"FAILED {rule_name}: observed={checks[rule_name]['observed']}, required={threshold_desc}"
            )

    approved = len(reasons) == 0
    if approved:
        reasons.append(
            f"APPROVED ({cfg.gate_version}): {candidate_name} passed all {len(rules)} Quality Gate criteria "
            f"(PR-AUC={cand_pr_auc:.4f}, +{pr_gain:.4f} vs {baseline_name}, "
            f"ROC-AUC={cand_roc_auc:.4f}, Recall={cand_recall:.4f}, Brier={cand_brier:.4f})."
        )

    return QualityGateDecision(
        gate_version=cfg.gate_version,
        approved=approved,
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        reasons=reasons,
        checks=checks,
    )
