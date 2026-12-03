"""Production monitoring: zero-PII inference logging and Data/Score Drift detection (PSI + KS).

Design invariants:
- ZERO personally identifiable information (PII) is accepted or persisted in inference logs.
- Both Delta (Databricks Unity Catalog) and local JSONL persistence are supported.
- Drift checks combine Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    DATABRICKS_CATALOG,
    DATABRICKS_SCHEMA,
    MONITORING_LOGS_TABLE,
    PathConfig,
    RANDOM_STATE,
    format_repo_relative_path,
)

MONITORED_DRIFT_FEATURES: List[str] = [
    "inde_t",
    "ida_t",
    "ieg_t",
    "iaa_t",
    "ips_t",
    "ipp_t",
    "ipv_t",
    "ian_t",
    "defasagem_t",
    "idade_t",
    "tempo_passos_t",
    "fase_ord_t",
]

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.01
KS_MIN_EFFECT = 0.12


@dataclass
class InferenceLogRecord:
    """Structured, zero-PII inference telemetry record."""

    request_id: str
    timestamp_utc: str
    model_name: str
    model_version: str
    model_alias: str
    inference_backend: str
    status: str  # "ok" | "validation_error" | "backend_error"
    latency_ms: float
    risk_probability: Optional[float] = None
    flagged_for_triage: Optional[bool] = None
    priority_tier: Optional[str] = None
    inde_t: Optional[float] = None
    ida_t: Optional[float] = None
    ieg_t: Optional[float] = None
    ipv_t: Optional[float] = None
    fase_grupo_t: Optional[str] = None
    tipo_instituicao_t: Optional[str] = None
    error_summary: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _prepare_inference_logs_for_spark(
    dicts: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Any]:
    """Convert InferenceLogRecord dicts to Spark-Connect-safe typed rows + explicit StructType."""
    float_cols = {"latency_ms", "risk_probability", "inde_t", "ida_t", "ieg_t", "ipv_t"}
    bool_cols = {"flagged_for_triage"}
    str_cols = {
        "request_id",
        "timestamp_utc",
        "model_name",
        "model_version",
        "model_alias",
        "inference_backend",
        "status",
        "priority_tier",
        "fase_grupo_t",
        "tipo_instituicao_t",
        "error_summary",
    }

    clean_rows: List[Dict[str, Any]] = []
    for raw in dicts:
        row: Dict[str, Any] = {}
        for k, v in raw.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                row[k] = None
            elif k in float_cols:
                row[k] = float(v)
            elif k in bool_cols:
                row[k] = bool(v)
            elif k in str_cols:
                row[k] = str(v)
            else:
                row[k] = v
        clean_rows.append(row)

    try:
        from pyspark.sql import types as T

        schema = T.StructType(
            [
                T.StructField("request_id", T.StringType(), nullable=False),
                T.StructField("timestamp_utc", T.StringType(), nullable=False),
                T.StructField("model_name", T.StringType(), nullable=False),
                T.StructField("model_version", T.StringType(), nullable=False),
                T.StructField("model_alias", T.StringType(), nullable=False),
                T.StructField("inference_backend", T.StringType(), nullable=False),
                T.StructField("status", T.StringType(), nullable=False),
                T.StructField("latency_ms", T.DoubleType(), nullable=False),
                T.StructField("risk_probability", T.DoubleType(), nullable=True),
                T.StructField("flagged_for_triage", T.BooleanType(), nullable=True),
                T.StructField("priority_tier", T.StringType(), nullable=True),
                T.StructField("inde_t", T.DoubleType(), nullable=True),
                T.StructField("ida_t", T.DoubleType(), nullable=True),
                T.StructField("ieg_t", T.DoubleType(), nullable=True),
                T.StructField("ipv_t", T.DoubleType(), nullable=True),
                T.StructField("fase_grupo_t", T.StringType(), nullable=True),
                T.StructField("tipo_instituicao_t", T.StringType(), nullable=True),
                T.StructField("error_summary", T.StringType(), nullable=True),
            ]
        )
    except ImportError:
        schema = None

    return clean_rows, schema


def persist_inference_logs(
    records: Sequence[InferenceLogRecord],
    path_config: Optional[PathConfig] = None,
    spark: Any = None,
) -> str:
    """Append non-PII inference logs to Databricks Delta table or local JSONL."""
    if not records:
        raise ValueError("persist_inference_logs recebeu lista vazia de registros.")

    paths = path_config or PathConfig()
    paths.ensure_dirs()
    dicts = [r.to_dict() for r in records]

    if spark is not None:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}")
        clean_rows, log_schema = _prepare_inference_logs_for_spark(dicts)
        sdf = (
            spark.createDataFrame(clean_rows, schema=log_schema)
            if log_schema is not None
            else spark.createDataFrame(clean_rows)
        )
        (
            sdf.write.format("delta")
            .mode("append")
            .option("mergeSchema", "true")
            .saveAsTable(MONITORING_LOGS_TABLE)
        )
        return MONITORING_LOGS_TABLE

    log_dir = paths.artifacts_dir / "inference_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "inference_logs.jsonl"
    with log_file.open("a", encoding="utf-8") as fh:
        for d in dicts:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    return str(log_file)


def load_inference_logs(
    path_config: Optional[PathConfig] = None,
    spark: Any = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Read recent inference logs from Databricks Delta or local JSONL."""
    if spark is not None:
        return spark.table(MONITORING_LOGS_TABLE).orderBy("timestamp_utc", ascending=False).limit(limit).toPandas()

    paths = path_config or PathConfig()
    log_file = paths.artifacts_dir / "inference_logs" / "inference_logs.jsonl"
    if not log_file.is_file():
        return pd.DataFrame()
    lines = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return pd.DataFrame()
    return pd.DataFrame(lines[-limit:])


def compute_psi(
    reference_values: np.ndarray,
    current_values: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin edges."""
    ref = np.asarray(reference_values, dtype=float)
    cur = np.asarray(current_values, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) < 5 or len(cur) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Degenerate/constant feature (e.g. discrete 2 values) -> fallback to value counts
        cats = np.union1d(np.unique(ref), np.unique(cur))
        ref_props = np.array([(ref == c).mean() for c in cats], dtype=float)
        cur_props = np.array([(cur == c).mean() for c in cats], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        ref_props = ref_counts / max(ref_counts.sum(), 1)
        cur_props = cur_counts / max(cur_counts.sum(), 1)

    ref_props = np.clip(ref_props, eps, None)
    cur_props = np.clip(cur_props, eps, None)
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()

    psi_val = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return max(0.0, psi_val)


def classify_psi(psi_val: float) -> str:
    if psi_val >= PSI_CRITICAL_THRESHOLD:
        return "SEVERE_DRIFT"
    if psi_val >= PSI_WARNING_THRESHOLD:
        return "MODERATE_DRIFT"
    return "STABLE"


def evaluate_batch_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    batch_name: str,
    monitored_features: Sequence[str] = MONITORED_DRIFT_FEATURES,
    ref_scores: Optional[np.ndarray] = None,
    cur_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute per-feature PSI, KS test, mean/null shifts, and optional score drift."""
    if len(reference_df) == 0 or len(current_df) == 0:
        raise ValueError("reference_df e current_df não podem ser vazios para cálculo de drift.")

    feature_reports: List[Dict[str, Any]] = []
    severe_features: List[str] = []
    moderate_features: List[str] = []

    for col in monitored_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_s = pd.to_numeric(reference_df[col], errors="coerce")
        cur_s = pd.to_numeric(current_df[col], errors="coerce")

        ref_valid = ref_s.dropna().to_numpy(dtype=float)
        cur_valid = cur_s.dropna().to_numpy(dtype=float)

        psi = compute_psi(ref_valid, cur_valid)
        psi_status = classify_psi(psi)

        if len(ref_valid) >= 5 and len(cur_valid) >= 5:
            ks_res = ks_2samp(ref_valid, cur_valid)
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)
        else:
            ks_stat, ks_pval = 0.0, 1.0

        ks_alert = bool(ks_pval < KS_ALPHA and ks_stat >= KS_MIN_EFFECT)
        null_shift = float(cur_s.isna().mean() - ref_s.isna().mean())

        if psi_status == "SEVERE_DRIFT" or abs(null_shift) >= 0.15:
            severe_features.append(col)
        elif psi_status == "MODERATE_DRIFT" or ks_alert:
            moderate_features.append(col)

        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "psi_status": psi_status,
                "ks_stat": round(ks_stat, 4),
                "ks_pvalue": round(ks_pval, 6),
                "ks_alert": ks_alert,
                "ref_mean": round(float(np.mean(ref_valid)), 4) if len(ref_valid) else None,
                "cur_mean": round(float(np.mean(cur_valid)), 4) if len(cur_valid) else None,
                "null_rate_ref": round(float(ref_s.isna().mean()), 4),
                "null_rate_cur": round(float(cur_s.isna().mean()), 4),
                "null_rate_shift": round(null_shift, 4),
            }
        )

    score_drift: Optional[Dict[str, Any]] = None
    if ref_scores is not None and cur_scores is not None:
        s_psi = compute_psi(ref_scores, cur_scores)
        s_ks = ks_2samp(ref_scores, cur_scores)
        score_drift = {
            "score_psi": round(s_psi, 4),
            "score_psi_status": classify_psi(s_psi),
            "score_ks_stat": round(float(s_ks.statistic), 4),
            "score_ks_pvalue": round(float(s_ks.pvalue), 6),
            "ref_mean_score": round(float(np.mean(ref_scores)), 4),
            "cur_mean_score": round(float(np.mean(cur_scores)), 4),
        }

    overall_status = "STABLE"
    if len(severe_features) > 0 or (score_drift and score_drift["score_psi_status"] == "SEVERE_DRIFT"):
        overall_status = "CRITICAL_DRIFT"
    elif len(moderate_features) > 0 or (score_drift and score_drift["score_psi_status"] == "MODERATE_DRIFT"):
        overall_status = "WARNING_DRIFT"

    return {
        "batch_name": batch_name,
        "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_reference": int(len(reference_df)),
        "n_current": int(len(current_df)),
        "overall_status": overall_status,
        "n_severe_features": len(severe_features),
        "n_moderate_features": len(moderate_features),
        "severe_features": severe_features,
        "moderate_features": moderate_features,
        "score_drift": score_drift,
        "features": feature_reports,
    }


def run_drift_simulation(
    reference_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    score_fn: Callable[[pd.DataFrame], np.ndarray],
    path_config: Optional[PathConfig] = None,
) -> Dict[str, Any]:
    """Run documented drift comparison: Healthy Batch vs Real OOT (2024->2025) vs Simulated Severe Drift."""
    paths = path_config or PathConfig()
    paths.ensure_dirs()
    rng = np.random.default_rng(RANDOM_STATE)

    # 1. Healthy batch (in-distribution sample with minimal normal noise)
    healthy_df = reference_df.sample(n=min(300, len(reference_df)), replace=True, random_state=RANDOM_STATE).copy()
    for col in ("inde_t", "ida_t", "ieg_t", "ipv_t"):
        if col in healthy_df.columns:
            noise = rng.normal(0.0, 0.05, size=len(healthy_df))
            healthy_df[col] = (healthy_df[col] + noise).clip(0.0, 10.0)

    # 2. Simulated Severe Drift batch (structural drop in academic & engagement indicators + missingness spike)
    drifted_df = reference_df.sample(n=min(300, len(reference_df)), replace=True, random_state=RANDOM_STATE + 1).copy()
    shifts = {"inde_t": -1.4, "ida_t": -1.8, "ieg_t": -1.6, "ipv_t": -1.2, "ips_t": -0.9}
    for col, delta in shifts.items():
        if col in drifted_df.columns:
            drifted_df[col] = (drifted_df[col] + delta + rng.normal(0, 0.25, size=len(drifted_df))).clip(0.0, 10.0)
    # Inject +20 p.p. additional missingness in ipp_t (sampled from non-null rows) to test null-shift detector
    non_null_ipp = drifted_df.index[drifted_df["ipp_t"].notna()]
    n_to_null = min(len(non_null_ipp), int(round(0.20 * len(drifted_df))))
    if n_to_null > 0:
        miss_idx = (
            pd.Series(non_null_ipp)
            .sample(n=n_to_null, random_state=RANDOM_STATE)
            .to_numpy()
        )
        drifted_df.loc[miss_idx, "ipp_t"] = np.nan

    ref_scores = score_fn(reference_df)
    healthy_scores = score_fn(healthy_df)
    oot_scores = score_fn(oot_df)
    drifted_scores = score_fn(drifted_df)

    rep_healthy = evaluate_batch_drift(
        reference_df, healthy_df, batch_name="lote_saudavel_simulado",
        ref_scores=ref_scores, cur_scores=healthy_scores,
    )
    rep_oot = evaluate_batch_drift(
        reference_df, oot_df, batch_name="lote_real_oot_2024_2025",
        ref_scores=ref_scores, cur_scores=oot_scores,
    )
    rep_drifted = evaluate_batch_drift(
        reference_df, drifted_df, batch_name="lote_drift_severo_simulado",
        ref_scores=ref_scores, cur_scores=drifted_scores,
    )

    # Generate comparison plot
    plots_dir = paths.artifacts_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plots_dir / "drift_monitoring_simulation.png"

    feats = [f["feature"] for f in rep_healthy["features"]]
    psi_h = [f["psi"] for f in rep_healthy["features"]]
    psi_o = [f["psi"] for f in rep_oot["features"]]
    psi_d = [f["psi"] for f in rep_drifted["features"]]

    x = np.arange(len(feats))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w, psi_h, w, label=f"Saudável ({rep_healthy['overall_status']})", color="#2e7d32")
    ax.bar(x, psi_o, w, label=f"OOT Real 24->25 ({rep_oot['overall_status']})", color="#1565c0")
    ax.bar(x + w, psi_d, w, label=f"Drift Simulado ({rep_drifted['overall_status']})", color="#c62828")
    ax.axhline(PSI_WARNING_THRESHOLD, color="orange", ls="--", lw=1.4, label="Alerta Moderado (PSI=0.10)")
    ax.axhline(PSI_CRITICAL_THRESHOLD, color="red", ls=":", lw=1.6, label="Drift Crítico (PSI=0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(feats, rotation=35, ha="right")
    ax.set_ylabel("PSI (Population Stability Index)")
    ax.set_title("Monitoramento de Data Drift (PSI): Lote Saudável vs. OOT Real vs. Lote com Drift")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    report_bundle = {
        "healthy_batch": rep_healthy,
        "real_oot_batch": rep_oot,
        "simulated_drifted_batch": rep_drifted,
        "plot_path": format_repo_relative_path(plot_path, paths.project_root),
    }
    (paths.artifacts_dir / "drift_report.json").write_text(
        json.dumps(report_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_bundle
