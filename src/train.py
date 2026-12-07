"""Model training, validation, calibration, explainability, MLflow tracking, and Quality Gate.

Scientific & MLOps guarantees:
- Strict Dev/Val (2022->2023, 2023->2024) vs. untouched Out-of-Time Test (2024->2025).
- Grouped CV (StratifiedGroupKFold by student_uid) AND group-aware inner probability calibration
  preventing multi-year student leakage across both outer and calibration folds.
- Nested OOF threshold evaluation prevents optimistic bias in CV recall/precision/F1.
- Strict temporal backtest inside Dev (2022->2023 train -> 2023->2024 val) reported alongside CV.
- Feature engineering (`FeatureEngineeringTransformer`) and preprocessing live inside the Pipeline,
  wrapped in `PassosMagicosServingModel` (PyFunc) with Pydantic validation for zero serving skew.
- Fail-closed Quality Gate: if a candidate fails the a priori Dev/Val gate, OOT is NEVER touched
  and `artifacts/champion_model.joblib` is NOT overwritten.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_MODEL_FEATURES,
    GATE_V1_LEGACY_CONFIG,
    GATE_V2_ADR002_CONFIG,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    OPTIONAL_RAW_INPUT_FEATURES,
    PathConfig,
    QualityGateConfig,
    RANDOM_STATE,
    RAW_INPUT_FEATURES,
    TARGET_COL,
    is_databricks,
)
from src.features import FeatureEngineeringTransformer
from src.quality import (
    QualityGateDecision,
    QualityReport,
    check_zero_leakage_columns,
    evaluate_model_quality_gate,
)
from src.serving_model import (
    GroupCalibratedClassifier,
    PassosMagicosServingModel,
    coerce_raw_input_dataframe,
)


def configure_mlflow(
    experiment_name: str = "passos-magicos-risco-acompanhamento-t1",
    path_config: Optional[PathConfig] = None,
) -> str:
    """Configure MLflow tracking URI cleanly for Databricks or local SQLite/file store."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()

    if is_databricks():
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
        exp_path = (
            experiment_name
            if experiment_name.startswith("/")
            else f"/Shared/{experiment_name}"
        )
        mlflow.set_experiment(exp_path)
        return exp_path

    db_path = (paths.project_root / "mlflow.db").resolve()
    tracking_uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    existing_exp = client.get_experiment_by_name(experiment_name)
    if existing_exp is None:
        client.create_experiment(
            name=experiment_name,
            artifact_location=paths.mlflow_tracking_dir.resolve().as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    return experiment_name


def _log_pyfunc_model_compat(
    python_model: mlflow.pyfunc.PythonModel,
    artifact_name: str,
    signature: Any,
    input_example: pd.DataFrame,
    code_dir: Path,
) -> Any:
    """Log skew-free PyFunc model supporting both MLflow 3.x (`name=`) and 2.x (`artifact_path=`)."""
    sig = inspect.signature(mlflow.pyfunc.log_model)
    kwargs: Dict[str, Any] = {
        "python_model": python_model,
        "signature": signature,
        "input_example": input_example,
        "code_paths": [str(code_dir)],
        "pip_requirements": [
            "mlflow>=2.19.0",
            "numpy>=1.26.0,<3.0.0",
            "pandas>=2.2.0,<3.0.0",
            "scikit-learn>=1.5.0,<2.0.0",
            "scipy>=1.13.0,<2.0.0",
            "pydantic>=2.9.0,<3.0.0",
            "cloudpickle>=3.0.0,<4.0.0",
        ],
    }
    if "name" in sig.parameters:
        kwargs["name"] = artifact_name
    else:
        kwargs["artifact_path"] = artifact_name
    return mlflow.pyfunc.log_model(**kwargs)


def build_preprocessor() -> ColumnTransformer:
    """Leakage-free ColumnTransformer fitted strictly inside each CV fold."""
    num_pipe = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, MODEL_NUMERIC_FEATURES),
            ("cat", cat_pipe, MODEL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _fit_estimator_with_optional_groups(
    est: Any, X: pd.DataFrame, y: np.ndarray, groups: Optional[np.ndarray] = None
) -> Any:
    """Pass `groups` when estimator is group-aware (e.g., GroupCalibratedClassifier)."""
    if isinstance(est, GroupCalibratedClassifier):
        return est.fit(X, y, groups=groups)
    return est.fit(X, y)


def build_model_registry() -> Dict[str, Tuple[str, Any]]:
    """Return dictionary of {model_name: (role, sklearn_estimator)} accepting RAW_INPUT_FEATURES."""
    preprocessor = build_preprocessor()
    fe = FeatureEngineeringTransformer()

    # Baseline 1: Statistical prior baseline (no signal)
    dummy_pipe = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            ("clf", DummyClassifier(strategy="prior")),
        ]
    )

    # Baseline 2: Simple business-rule baseline using ONLY current INDE_t
    inde_only_prep = ColumnTransformer(
        transformers=[
            (
                "inde_only",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["inde_t"],
            )
        ],
        remainder="drop",
    )
    heuristic_inde_pipe = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", inde_only_prep),
            ("clf", LogisticRegression(C=1.0, random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )

    # Candidate 1: Regularized Logistic Regression (interpretable, naturally calibrated)
    logreg_pipe = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            ("clf", LogisticRegression(C=0.25, random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )

    # Candidate 2: Random Forest + Group-Aware Platt Sigmoid Calibration (zero student leakage)
    rf_base = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=12,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_cal = GroupCalibratedClassifier(estimator=rf_base, method="sigmoid", n_splits=5)

    # Candidate 3: Extra Trees + Group-Aware Platt Sigmoid Calibration (zero student leakage)
    et_base = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    et_cal = GroupCalibratedClassifier(estimator=et_base, method="sigmoid", n_splits=5)

    # Candidate 4: Regularized HistGradientBoosting (natively well-calibrated log-loss)
    hgb_reg = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_depth=3,
                    learning_rate=0.03,
                    min_samples_leaf=30,
                    l2_regularization=5.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # Candidate 5: GradientBoosting (shallow trees + subsampling)
    gb_reg = Pipeline(
        steps=[
            ("fe", clone(fe)),
            ("prep", clone(preprocessor)),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.03,
                    subsample=0.8,
                    min_samples_leaf=25,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return {
        "baseline_dummy": ("baseline", dummy_pipe),
        "baseline_heuristic_inde": ("baseline", heuristic_inde_pipe),
        "candidate_logreg_l2": ("candidate", logreg_pipe),
        "candidate_rf_calibrated": ("candidate", rf_cal),
        "candidate_et_calibrated": ("candidate", et_cal),
        "candidate_hgb_reg": ("candidate", hgb_reg),
        "candidate_gb_reg": ("candidate", gb_reg),
    }


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    gate_cfg: QualityGateConfig,
) -> Tuple[float, pd.DataFrame]:
    """Select decision threshold strictly on Dev/Val OOF minimizing FN/FP operational cost.

    Cost = fn_cost_weight * FN + fp_cost_weight * FP, subject to Recall >= gate_cfg.min_recall
    when feasible (falls back to global minimum cost if no threshold hits min_recall).
    """
    rows = []
    for thr in np.round(np.arange(0.10, 0.81, 0.01), 2):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rec = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cost = gate_cfg.fn_cost_weight * fn + gate_cfg.fp_cost_weight * fp
        rows.append(
            {
                "threshold": float(thr),
                "recall": float(rec),
                "precision": float(prec),
                "f1": float(f1),
                "expected_cost": float(cost),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    sweep_df = pd.DataFrame(rows)
    feasible = sweep_df[sweep_df["recall"] >= gate_cfg.min_recall]
    if len(feasible) > 0:
        best_row = feasible.sort_values(
            by=["expected_cost", "f1"], ascending=[True, False]
        ).iloc[0]
    else:
        best_row = sweep_df.sort_values(
            by=["expected_cost", "f1"], ascending=[True, False]
        ).iloc[0]
    return float(best_row["threshold"]), sweep_df


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    prefix: str = "",
    y_pred_override: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_pred = y_pred_override if y_pred_override is not None else (y_prob >= threshold).astype(int)
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}pr_auc": float(average_precision_score(y_true, y_prob)),
        f"{p}roc_auc": float(roc_auc_score(y_true, y_prob)),
        f"{p}recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{p}precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{p}f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{p}brier": float(brier_score_loss(y_true, y_prob)),
    }


def compute_segment_error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute disaggregated error metrics across operational segments (anti-hidden-error check)."""
    tmp = df.copy()
    tmp["_y_true"] = y_true
    tmp["_y_prob"] = y_prob
    tmp["_y_pred"] = (y_prob >= threshold).astype(int)
    tmp["tempo_passos_grupo"] = pd.cut(
        tmp["tempo_passos_t"],
        bins=[-1, 1, 3, 20],
        labels=["0_a_1_ano", "2_a_3_anos", "4_ou_mais_anos"],
    ).astype(str)

    segments_out: Dict[str, List[Dict[str, Any]]] = {}
    for seg_col in ("fase_grupo_t", "tipo_instituicao_t", "tempo_passos_grupo"):
        rows = []
        for grp_name, grp in tmp.groupby(seg_col, dropna=False):
            n = len(grp)
            n_pos = int(grp["_y_true"].sum())
            rec = float(recall_score(grp["_y_true"], grp["_y_pred"], zero_division=0))
            prec = float(precision_score(grp["_y_true"], grp["_y_pred"], zero_division=0))
            f1 = float(f1_score(grp["_y_true"], grp["_y_pred"], zero_division=0))
            pr_auc = (
                float(average_precision_score(grp["_y_true"], grp["_y_prob"]))
                if 0 < n_pos < n
                else float("nan")
            )
            roc_auc = (
                float(roc_auc_score(grp["_y_true"], grp["_y_prob"]))
                if 0 < n_pos < n
                else float("nan")
            )
            tn, fp, fn, tp = confusion_matrix(
                grp["_y_true"], grp["_y_pred"], labels=[0, 1]
            ).ravel()
            rows.append(
                {
                    "segment": str(grp_name),
                    "n": int(n),
                    "n_pos": n_pos,
                    "prevalence": round(n_pos / max(n, 1), 4),
                    "pr_auc": None if np.isnan(pr_auc) else round(pr_auc, 4),
                    "roc_auc": None if np.isnan(roc_auc) else round(roc_auc, 4),
                    "recall": round(rec, 4),
                    "precision": round(prec, 4),
                    "f1": round(f1, 4),
                    "fp": int(fp),
                    "fn": int(fn),
                }
            )
        segments_out[seg_col] = rows
    return segments_out


def compute_casa_magica_sensitivity(
    oot_df: pd.DataFrame,
    y_oot: np.ndarray,
    oot_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Audit OOT sensitivity to Casa Mágica (Fase 11) formula change in 2025 (0.5*IDA, no IAN)."""
    if "eh_casa_magica_t1" not in oot_df.columns:
        return {}
    cm_mask = (oot_df["eh_casa_magica_t1"].to_numpy() == 1)
    non_cm_mask = ~cm_mask
    out: Dict[str, Any] = {
        "full_oot": {
            "n": int(len(y_oot)),
            "n_pos": int(y_oot.sum()),
            **compute_classification_metrics(y_oot, oot_prob, threshold),
        }
    }
    if non_cm_mask.sum() > 0 and 0 < y_oot[non_cm_mask].sum() < non_cm_mask.sum():
        out["excluding_casa_magica_t1"] = {
            "n": int(non_cm_mask.sum()),
            "n_pos": int(y_oot[non_cm_mask].sum()),
            **compute_classification_metrics(y_oot[non_cm_mask], oot_prob[non_cm_mask], threshold),
        }
    if cm_mask.sum() > 0:
        n_cm = int(cm_mask.sum())
        n_pos_cm = int(y_oot[cm_mask].sum())
        cm_entry: Dict[str, Any] = {
            "n": n_cm,
            "n_pos": n_pos_cm,
            "prevalence": round(n_pos_cm / max(n_cm, 1), 4),
        }
        if 0 < n_pos_cm < n_cm:
            cm_entry.update(compute_classification_metrics(y_oot[cm_mask], oot_prob[cm_mask], threshold))
        out["only_casa_magica_t1"] = cm_entry
    return out


def _save_diagnostic_plots(
    plots_dir: Path,
    y_dev: np.ndarray,
    oof_probs: Dict[str, np.ndarray],
    champion_name: str,
    sweep_df: pd.DataFrame,
    frozen_threshold: float,
    y_oot: np.ndarray,
    oot_prob: np.ndarray,
    perm_imp_df: pd.DataFrame,
    oot_segments: Dict[str, List[Dict[str, Any]]],
) -> List[Path]:
    """Generate diagnostic matplotlib figures for MLflow & technical report."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. PR & ROC curves comparing baselines vs candidates (Dev OOF)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probs in oof_probs.items():
        prec, rec, _ = precision_recall_curve(y_dev, probs)
        ap = average_precision_score(y_dev, probs)
        lw = 2.5 if name == champion_name else 1.4
        axes[0].plot(rec, prec, lw=lw, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_dev, probs)
        auc = roc_auc_score(y_dev, probs)
        axes[1].plot(fpr, tpr, lw=lw, label=f"{name} (AUC={auc:.3f})")

    axes[0].set_title("Precision-Recall (Dev/Val OOF — Grouped CV)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title("ROC Curve (Dev/Val OOF — Grouped CV)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    p1 = plots_dir / "pr_roc_dev_oof.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Calibration Curve (Dev OOF vs OOT Test)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    prob_true_dev, prob_pred_dev = calibration_curve(
        y_dev, oof_probs[champion_name], n_bins=8, strategy="quantile"
    )
    prob_true_oot, prob_pred_oot = calibration_curve(
        y_oot, oot_prob, n_bins=8, strategy="quantile"
    )
    ax.plot([0, 1], [0, 1], "k--", label="Perfeitamente calibrado")
    ax.plot(prob_pred_dev, prob_true_dev, "o-", label=f"Dev OOF ({champion_name})")
    ax.plot(prob_pred_oot, prob_true_oot, "s-", label="Teste OOT (2024->2025)")
    ax.set_title("Curva de Calibração de Probabilidades")
    ax.set_xlabel("Probabilidade Prevista Média")
    ax.set_ylabel("Frequência Observada")
    ax.legend()
    ax.grid(alpha=0.3)
    p2 = plots_dir / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Cost-sensitive Threshold Sweep (Dev OOF)
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax1.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", lw=2)
    ax1.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", lw=2)
    ax1.plot(sweep_df["threshold"], sweep_df["f1"], label="F1", lw=1.8, ls="--")
    ax1.axvline(frozen_threshold, color="red", ls=":", lw=2, label=f"Threshold={frozen_threshold:.2f}")
    ax1.set_xlabel("Threshold de Decisão")
    ax1.set_ylabel("Métrica")
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        sweep_df["threshold"],
        sweep_df["expected_cost"],
        color="black",
        alpha=0.6,
        lw=2,
        label="Custo Esperado (3*FN + 1*FP)",
    )
    ax2.set_ylabel("Custo Esperado (Dev OOF)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    ax1.set_title("Otimização de Threshold Orientada a Custo (Dev/Val OOF)")
    p3 = plots_dir / "threshold_cost_curve.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Permutation Importance over RAW inputs (no collinear duplicate dilution)
    top_imp = perm_imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"])
    ax.set_xlabel("Queda Média em PR-AUC (Permutation Importance — Features Brutas)")
    ax.set_title("Importância Preditiva por Permutação (Associação, Não Causalidade)")
    ax.grid(axis="x", alpha=0.3)
    p4 = plots_dir / "permutation_importance.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Segment Error Analysis on OOT (2024->2025)
    fase_rows = oot_segments["fase_grupo_t"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    segs = [r["segment"] for r in fase_rows]
    recs = [r["recall"] for r in fase_rows]
    precs = [r["precision"] for r in fase_rows]
    x = np.arange(len(segs))
    w = 0.35
    ax.bar(x - w / 2, recs, w, label="Recall")
    ax.bar(x + w / 2, precs, w, label="Precision")
    ax.set_xticks(x)
    ax.set_xticklabels(segs)
    ax.set_ylim(0, 1.05)
    ax.set_title("Desempenho Segmentado por Faixa de Fase (Teste OOT 2024->2025)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p5 = plots_dir / "segment_error_analysis_oot.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    return saved


def _build_reference_stats(dev_df: pd.DataFrame) -> Dict[str, Any]:
    """Persist reference feature distributions (numeric + categorical) from Dev split."""
    numeric_stats: Dict[str, Any] = {}
    for col in MODEL_NUMERIC_FEATURES:
        if col not in dev_df.columns:
            continue
        s = dev_df[col].dropna().astype(float)
        if len(s) == 0:
            continue
        quantiles = np.quantile(s, np.linspace(0.0, 1.0, 11)).tolist()
        numeric_stats[col] = {
            "count": int(len(s)),
            "null_rate": float(dev_df[col].isna().mean()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "decile_edges": quantiles,
        }

    cat_cols = list(dict.fromkeys(MODEL_CATEGORICAL_FEATURES + ["pedra_anterior_t"]))
    categorical_stats: Dict[str, Dict[str, float]] = {}
    for col in cat_cols:
        if col not in dev_df.columns:
            continue
        vc = dev_df[col].fillna("MISSING").astype(str).value_counts(normalize=True)
        categorical_stats[col] = {str(k): round(float(v), 6) for k, v in vc.items()}

    return {
        "n_reference_rows": int(len(dev_df)),
        "numeric_features": numeric_stats,
        "categorical_features": categorical_stats,
    }


def run_training_pipeline(
    gold_df: pd.DataFrame,
    gold_quality_report: QualityReport,
    path_config: Optional[PathConfig] = None,
    gate_config: Optional[QualityGateConfig] = None,
    experiment_name: str = "passos-magicos-risco-acompanhamento-t1",
) -> Dict[str, Any]:
    """Execute full MLflow experiment suite, fail-closed Quality Gate, and frozen OOT evaluation."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()
    gate_cfg = gate_config or QualityGateConfig()

    # Programmatic zero-leakage assertion right before training
    leak_raw = check_zero_leakage_columns(RAW_INPUT_FEATURES, layer="training_raw_inputs")
    leak_eng = check_zero_leakage_columns(ALL_MODEL_FEATURES, layer="training_features")
    if not leak_raw.passed or not leak_eng.passed:
        raise ValueError(
            f"Data leakage detected in training features: raw={leak_raw.observed}, eng={leak_eng.observed}"
        )

    exp_used = configure_mlflow(experiment_name=experiment_name, path_config=paths)

    dev_df = gold_df[gold_df["split"] == "dev"].reset_index(drop=True)
    oot_df = gold_df[gold_df["split"] == "oot_test"].reset_index(drop=True)

    X_dev = coerce_raw_input_dataframe(dev_df)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=int)
    groups_dev = dev_df["student_uid"].to_numpy()

    X_oot = coerce_raw_input_dataframe(oot_df)
    y_oot = oot_df[TARGET_COL].to_numpy(dtype=int)

    # Interannual strict temporal backtest inside Dev: train 2022->2023, validate 2023->2024
    mask_22 = (dev_df["ano_t"] == 2022).to_numpy()
    mask_23 = (dev_df["ano_t"] == 2023).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_splits = list(sgkf.split(X_dev, y_dev, groups_dev))
    models = build_model_registry()

    results_summary: Dict[str, Dict[str, Any]] = {}
    oof_predictions: Dict[str, np.ndarray] = {}
    sweep_tables: Dict[str, pd.DataFrame] = {}

    for model_name, (role, estimator) in models.items():
        oof_prob = np.zeros(len(dev_df), dtype=float)
        fold_pr_aucs = []
        fold_roc_aucs = []

        for train_idx, val_idx in cv_splits:
            est_fold = clone(estimator)
            _fit_estimator_with_optional_groups(
                est_fold, X_dev.iloc[train_idx], y_dev[train_idx], groups=groups_dev[train_idx]
            )
            probs = est_fold.predict_proba(X_dev.iloc[val_idx])[:, 1]
            oof_prob[val_idx] = probs
            fold_pr_aucs.append(float(average_precision_score(y_dev[val_idx], probs)))
            fold_roc_aucs.append(float(roc_auc_score(y_dev[val_idx], probs)))

        # Unbiased Nested OOF threshold evaluation: each fold's threshold is tuned strictly on != fold
        oof_pred_nested = np.zeros(len(dev_df), dtype=int)
        nested_thresholds: List[float] = []
        for train_idx, val_idx in cv_splits:
            thr_k, _ = optimize_cost_threshold(y_dev[train_idx], oof_prob[train_idx], gate_cfg)
            nested_thresholds.append(thr_k)
            oof_pred_nested[val_idx] = (oof_prob[val_idx] >= thr_k).astype(int)

        # Single production threshold selected on full Dev OOF
        opt_thr, sweep_df = optimize_cost_threshold(y_dev, oof_prob, gate_cfg)
        cv_metrics = compute_classification_metrics(
            y_dev, oof_prob, opt_thr, prefix="cv", y_pred_override=oof_pred_nested
        )
        cv_metrics["cv_pr_auc_fold_std"] = float(np.std(fold_pr_aucs))
        cv_metrics["cv_roc_auc_fold_std"] = float(np.std(fold_roc_aucs))
        cv_metrics["cv_nested_thr_mean"] = float(np.mean(nested_thresholds))
        cv_metrics["cv_nested_thr_std"] = float(np.std(nested_thresholds))

        # Strict temporal backtest inside Dev (2022->2023 training -> 2023->2024 validation)
        temp_metrics: Dict[str, float] = {}
        if mask_22.sum() > 10 and mask_23.sum() > 10:
            est_temp = clone(estimator)
            _fit_estimator_with_optional_groups(
                est_temp, X_dev.iloc[mask_22], y_dev[mask_22], groups=groups_dev[mask_22]
            )
            prob_23 = est_temp.predict_proba(X_dev.iloc[mask_23])[:, 1]
            # Tune temporal threshold strictly on 2022->2023 OOF (zero leakage from 2023->2024)
            thr_22, _ = optimize_cost_threshold(y_dev[mask_22], oof_prob[mask_22], gate_cfg)
            temp_metrics = compute_classification_metrics(
                y_dev[mask_23], prob_23, thr_22, prefix="dev_temp_23_24"
            )
            prev_23 = float(y_dev[mask_23].mean())
            if prev_23 > 0:
                temp_metrics["dev_temp_23_24_pr_auc_lift"] = float(
                    temp_metrics["dev_temp_23_24_pr_auc"] / prev_23
                )

        oof_predictions[model_name] = oof_prob
        sweep_tables[model_name] = sweep_df

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "model_role": role,
                    "target_col": TARGET_COL,
                    "cv_strategy": "StratifiedGroupKFold_5_by_student_uid_with_nested_threshold",
                    "calibration_group_aware": "true",
                    "oot_untouched_during_selection": "true",
                }
            )
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "role": role,
                    "n_dev_rows": len(dev_df),
                    "n_raw_input_features": len(RAW_INPUT_FEATURES),
                    "n_internal_model_features": len(ALL_MODEL_FEATURES),
                    "fn_cost_weight": gate_cfg.fn_cost_weight,
                    "fp_cost_weight": gate_cfg.fp_cost_weight,
                    "selected_threshold_dev_oof": opt_thr,
                }
            )
            mlflow.log_metrics({**cv_metrics, **temp_metrics})

            results_summary[model_name] = {
                "run_id": run.info.run_id,
                "role": role,
                "threshold_dev_oof": opt_thr,
                "nested_fold_thresholds": nested_thresholds,
                **cv_metrics,
                **temp_metrics,
            }

    # Select best candidate strictly by Dev/Val CV (NEVER touching OOT!)
    candidate_names = [m for m, (r, _) in models.items() if r == "candidate"]
    champion_name = sorted(
        candidate_names,
        key=lambda m: (
            results_summary[m]["cv_pr_auc"],
            -results_summary[m]["cv_brier"],
        ),
        reverse=True,
    )[0]
    frozen_threshold = results_summary[champion_name]["threshold_dev_oof"]

    # Evaluate BOTH Gate v1 (legacy absolute PR-AUC >= 0.50 audit) and Gate v2 (ADR-002 active)
    dev_prevalence = float(y_dev.mean())
    gate_v1_audit: QualityGateDecision = evaluate_model_quality_gate(
        candidate_name=champion_name,
        candidate_cv_metrics=results_summary[champion_name],
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics=results_summary["baseline_heuristic_inde"],
        data_quality_report=gold_quality_report,
        config=GATE_V1_LEGACY_CONFIG,
        dev_prevalence=dev_prevalence,
    )
    gate_decision: QualityGateDecision = evaluate_model_quality_gate(
        candidate_name=champion_name,
        candidate_cv_metrics=results_summary[champion_name],
        baseline_name="baseline_heuristic_inde",
        baseline_cv_metrics=results_summary["baseline_heuristic_inde"],
        data_quality_report=gold_quality_report,
        config=gate_cfg,
        dev_prevalence=dev_prevalence,
    )

    # FAIL-CLOSED QUALITY GATE: if rejected, do NOT touch OOT and do NOT overwrite champion_model.joblib!
    if not gate_decision.approved:
        with mlflow.start_run(run_name=f"blocked_{champion_name}") as blocked_run:
            mlflow.set_tags(
                {
                    "model_name": champion_name,
                    "model_role": "quality_gate_blocked",
                    "quality_gate_version": gate_decision.gate_version,
                    "quality_gate_approved": "false",
                    "oot_evaluated": "false",
                    "target_col": TARGET_COL,
                }
            )
            mlflow.log_params(
                {
                    "champion_model_name": champion_name,
                    "frozen_threshold": frozen_threshold,
                    "quality_gate_version": gate_decision.gate_version,
                    "quality_gate_approved": False,
                }
            )
            mlflow.log_metrics(
                {
                    **{k: v for k, v in results_summary[champion_name].items() if isinstance(v, float)},
                    "quality_gate_passed_flag": 0.0,
                }
            )
            blocked_run_id = blocked_run.info.run_id

        summary = {
            "experiment_name": exp_used,
            "champion_model_name": champion_name,
            "champion_run_id": blocked_run_id,
            "champion_model_uri": None,
            "frozen_threshold": frozen_threshold,
            "dev_prevalence": round(dev_prevalence, 6),
            "oot_evaluated": False,
            "quality_gate": gate_decision.to_dict(),
            "quality_gate_v1_legacy_audit": gate_v1_audit.to_dict(),
            "dev_cv_comparison": results_summary,
            "oot_test_metrics_2024_2025": None,
            "casa_magica_oot_sensitivity": None,
            "dev_segment_analysis": None,
            "oot_segment_analysis": None,
            "top_permutation_importance": [],
        }
        (paths.artifacts_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary

    # Quality Gate APPROVED -> Fit winning candidate ONCE on full Dev split
    champion_model = clone(models[champion_name][1])
    _fit_estimator_with_optional_groups(champion_model, X_dev, y_dev, groups=groups_dev)

    # Evaluate ONCE on untouched Out-of-Time Test (2024->2025)
    oot_prob = champion_model.predict_proba(X_oot)[:, 1]
    oot_metrics = compute_classification_metrics(
        y_oot, oot_prob, threshold=frozen_threshold, prefix="oot"
    )
    oot_segments = compute_segment_error_analysis(
        oot_df, y_oot, oot_prob, threshold=frozen_threshold
    )
    dev_segments = compute_segment_error_analysis(
        dev_df, y_dev, oof_predictions[champion_name], threshold=frozen_threshold
    )
    casa_magica_sensitivity = compute_casa_magica_sensitivity(
        oot_df, y_oot, oot_prob, threshold=frozen_threshold
    )

    # Permutation Importance over RAW inputs (FeatureEngineeringTransformer recalculates derived cols!)
    perm = permutation_importance(
        champion_model,
        X_oot,
        y_oot,
        scoring="average_precision",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_imp_df = (
        pd.DataFrame(
            {
                "feature": RAW_INPUT_FEATURES,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Generate diagnostic plots
    plots_dir = paths.artifacts_dir / "plots"
    plot_paths = _save_diagnostic_plots(
        plots_dir=plots_dir,
        y_dev=y_dev,
        oof_probs=oof_predictions,
        champion_name=champion_name,
        sweep_df=sweep_tables[champion_name],
        frozen_threshold=frozen_threshold,
        y_oot=y_oot,
        oot_prob=oot_prob,
        perm_imp_df=perm_imp_df,
        oot_segments=oot_segments,
    )

    # Save reference feature statistics & Dev baseline sample WITH OOF scores (MED-03: no in-sample score bias)
    ref_stats = _build_reference_stats(dev_df)
    ref_stats_path = paths.artifacts_dir / "reference_feature_stats.json"
    ref_stats_path.write_text(json.dumps(ref_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    ref_dev_out = dev_df[list(dict.fromkeys(RAW_INPUT_FEATURES + ALL_MODEL_FEATURES))].copy()
    ref_dev_out.attrs = {}
    ref_dev_out["oof_risk_score"] = oof_predictions[champion_name].astype("float64")
    ref_dev_out.to_parquet(
        paths.artifacts_dir / "reference_dev_features.parquet", index=False
    )

    # Build skew-free PyFunc wrapper + signature over RAW_INPUT_FEATURES (19 cols, explicitly nullable optionals)
    pyfunc_wrapper = PassosMagicosServingModel(
        pipeline=champion_model, frozen_threshold=frozen_threshold
    )
    sig_sample = X_dev.head(8).copy()
    for opt_col in OPTIONAL_RAW_INPUT_FEATURES:
        if opt_col in sig_sample.columns:
            sig_sample.iloc[4, sig_sample.columns.get_loc(opt_col)] = (
                None if opt_col == "pedra_anterior_t" else np.nan
            )
    input_example = sig_sample.head(5).copy()
    signature = infer_signature(sig_sample, pyfunc_wrapper.predict(None, sig_sample))

    # Persist local bundle metadata alongside MLflow model (ONLY after gate approval)
    bundle_meta: Dict[str, Any] = {
        "champion_model_name": champion_name,
        "frozen_threshold": frozen_threshold,
        "tier_high_risk_threshold": round(
            min(0.95, frozen_threshold + gate_cfg.tier_high_risk_margin), 4
        ),
        "tier_watch_threshold": round(
            max(0.05, frozen_threshold - gate_cfg.tier_watch_margin), 4
        ),
        "raw_input_features": RAW_INPUT_FEATURES,
        "feature_columns": ALL_MODEL_FEATURES,
        "optional_raw_input_features": list(OPTIONAL_RAW_INPUT_FEATURES),
        "dev_prevalence": round(dev_prevalence, 6),
        "quality_gate_version": gate_decision.gate_version,
        "quality_gate_approved": gate_decision.approved,
        "quality_gate_reasons": gate_decision.reasons,
        "quality_gate_v1_legacy_approved": gate_v1_audit.approved,
        "quality_gate_v1_legacy_reasons": gate_v1_audit.reasons,
        "target_definition": "INDE_{t+1} <= 6.0 OR (INDE_{t+1} <= 7.0 AND delta_INDE <= -0.3)",
        "embedded_feature_engineering": True,
        "embedded_pydantic_validation": True,
    }
    bundle_meta_path = paths.artifacts_dir / "model_metadata.json"
    joblib.dump(champion_model, paths.artifacts_dir / "champion_model.joblib")

    with mlflow.start_run(run_name=f"champion_{champion_name}") as champ_run:
        mlflow.set_tags(
            {
                "model_name": champion_name,
                "model_role": "champion_candidate",
                "quality_gate_version": gate_decision.gate_version,
                "quality_gate_approved": "true",
                "quality_gate_v1_legacy_approved": str(gate_v1_audit.approved).lower(),
                "embedded_feature_engineering": "true",
                "embedded_pydantic_validation": "true",
                "oot_evaluated": "true",
                "target_col": TARGET_COL,
                "oot_split": "2024->2025",
            }
        )
        mlflow.log_params(
            {
                "champion_model_name": champion_name,
                "frozen_threshold": frozen_threshold,
                "n_dev_rows": len(dev_df),
                "n_oot_rows": len(oot_df),
                "n_raw_input_features": len(RAW_INPUT_FEATURES),
                "n_internal_model_features": len(ALL_MODEL_FEATURES),
                "dev_prevalence": round(dev_prevalence, 6),
                "quality_gate_version": gate_decision.gate_version,
                "quality_gate_approved": True,
                "quality_gate_v1_legacy_approved": gate_v1_audit.approved,
            }
        )
        mlflow.log_metrics(
            {
                **{k: v for k, v in results_summary[champion_name].items() if isinstance(v, float)},
                **oot_metrics,
                "cv_pr_auc_lift": float(results_summary[champion_name]["cv_pr_auc"] / dev_prevalence),
                "oot_pr_auc_lift": float(oot_metrics["oot_pr_auc"] / float(y_oot.mean())),
                "quality_gate_passed_flag": 1.0,
                "quality_gate_v1_legacy_passed_flag": 1.0 if gate_v1_audit.approved else 0.0,
            }
        )
        logged_model_info = _log_pyfunc_model_compat(
            python_model=pyfunc_wrapper,
            artifact_name="model",
            signature=signature,
            input_example=input_example,
            code_dir=paths.project_root / "src",
        )
        champion_run_id = champ_run.info.run_id
        champion_model_uri = str(
            getattr(logged_model_info, "model_uri", f"runs:/{champion_run_id}/model")
        )
        bundle_meta["champion_run_id"] = champion_run_id
        bundle_meta["champion_model_uri"] = champion_model_uri
        bundle_meta_path.write_text(
            json.dumps(bundle_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for p in plot_paths:
            mlflow.log_artifact(str(p), artifact_path="diagnostics")
        mlflow.log_artifact(str(bundle_meta_path), artifact_path="metadata")
        mlflow.log_artifact(str(ref_stats_path), artifact_path="monitoring")

    summary = {
        "experiment_name": exp_used,
        "champion_model_name": champion_name,
        "champion_run_id": champion_run_id,
        "champion_model_uri": champion_model_uri,
        "frozen_threshold": frozen_threshold,
        "dev_prevalence": round(dev_prevalence, 6),
        "oot_evaluated": True,
        "quality_gate": gate_decision.to_dict(),
        "quality_gate_v1_legacy_audit": gate_v1_audit.to_dict(),
        "dev_cv_comparison": results_summary,
        "oot_test_metrics_2024_2025": oot_metrics,
        "casa_magica_oot_sensitivity": casa_magica_sensitivity,
        "dev_segment_analysis": dev_segments,
        "oot_segment_analysis": oot_segments,
        "top_permutation_importance": perm_imp_df.head(15).to_dict(orient="records"),
    }
    summary_path = paths.artifacts_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    from src.data import build_silver_unified, ingest_bronze_from_excel
    from src.features import build_gold_transitions

    bronze_df, b_audit, _ = ingest_bronze_from_excel()
    silver_df, s_audit, _ = build_silver_unified(bronze_df)
    gold_df, g_audit, g_report = build_gold_transitions(
        silver_df,
        bronze_total_rows=b_audit["total_raw_rows"],
        dedup_removed_rows=s_audit["dedup_removed_2025"],
    )
    summary = run_training_pipeline(gold_df, g_report)
    print(json.dumps(
        {
            "champion": summary["champion_model_name"],
            "run_id": summary["champion_run_id"],
            "frozen_threshold": summary["frozen_threshold"],
            "quality_gate_approved": summary["quality_gate"]["approved"],
            "quality_gate_reasons": summary["quality_gate"]["reasons"],
            "oot_metrics": summary["oot_test_metrics_2024_2025"],
            "casa_magica_oot_sensitivity": summary["casa_magica_oot_sensitivity"],
        },
        indent=2,
        ensure_ascii=False,
    ))
