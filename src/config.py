"""Central configuration, contracts, leakage matrix, and Quality Gate thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Databricks Unity Catalog coordinates (Free Edition Serverless)
DATABRICKS_CATALOG = os.environ.get("DATABRICKS_CATALOG", "workspace")
DATABRICKS_SCHEMA = os.environ.get("DATABRICKS_SCHEMA", "passos_magicos")
UC_MODEL_NAME = f"{DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}.passos_magicos_risco_t1"
CHAMPION_ALIAS = "champion"

DEFAULT_XLSX_CANDIDATES = [
    os.environ.get("PEDE_XLSX_PATH", ""),
    f"/Volumes/{DATABRICKS_CATALOG}/{DATABRICKS_SCHEMA}/raw_files/BASE DE DADOS PEDE - DATATHON.xlsx",
    str(PROJECT_ROOT.parent / "BASE DE DADOS PEDE - DATATHON.xlsx"),
    str(PROJECT_ROOT / "data" / "BASE DE DADOS PEDE - DATATHON.xlsx"),
]

BRONZE_TABLE = f"{DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}.bronze_pede_raw"
SILVER_TABLE = f"{DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}.silver_pede_unified"
GOLD_TABLE = f"{DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}.gold_student_transitions"
MONITORING_LOGS_TABLE = (
    f"{DATABRICKS_CATALOG}.{DATABRICKS_SCHEMA}.monitoring_inference_logs"
)

# Target definition constants (prospective longitudinal t -> t+1)
# Aligned to PEDE 2025 official Pedra cutoffs: Quartzo <= 6.0, Ágata <= 7.0
TARGET_COL = "risco_acompanhamento_t1"
QUARTZO_CUTOFF = 6.0
AMETISTA_CUTOFF = 7.0
TOPAZIO_CUTOFF = 8.0
DROP_DELTA_CUTOFF = -0.3

# Temporal split definition (strict out-of-time separation)
DEV_TRANSITIONS: Tuple[Tuple[int, int], ...] = ((2022, 2023), (2023, 2024))
OOT_TRANSITIONS: Tuple[Tuple[int, int], ...] = ((2024, 2025),)
RANDOM_STATE = 42

# Exact raw input features available at the end of cycle t (zero leakage, 1:1 with inference API).
# Note: eh_casa_magica_t is excluded from model features due to zero variance across 100% of Dev
# (2022->2023 and 2023->2024), remaining only as an audit/sensitivity column in Gold.
RAW_NUMERIC_INPUT_FEATURES: List[str] = [
    "inde_t",
    "ian_t",
    "ida_t",
    "ieg_t",
    "iaa_t",
    "ips_t",
    "ipp_t",
    "ipv_t",
    "defasagem_t",
    "idade_t",
    "tempo_passos_t",
    "fase_ord_t",
    "mat_t",
    "por_t",
    "ing_t",
    "num_av_t",
]

RAW_CATEGORICAL_INPUT_FEATURES: List[str] = [
    "genero_t",
    "tipo_instituicao_t",
    "pedra_anterior_t",
]

RAW_INPUT_FEATURES: List[str] = (
    RAW_NUMERIC_INPUT_FEATURES + RAW_CATEGORICAL_INPUT_FEATURES
)

# Collinear exact duplicates (dist_quartzo_t, dist_ametista_t, media_notas_t) were removed
# to preserve permutation_importance interpretability and avoid redundant tree splits.
ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "min_indicador_t",
    "std_indicadores_t",
    "gap_auto_desempenho_t",
    "gap_engajamento_desempenho_t",
    "razao_ida_ieg_t",
    "academic_composite_t",
    "psychosocial_composite_t",
    "count_ind_below_6_t",
    "prop_ind_obs_below_6_t",
    "tem_nota_ingles_t",
    "abaixo_ametista_t",
    "em_quartzo_t",
    "pedra_anterior_ord_t",
    "delta_pedra_anterior_t",
    "tem_historico_pedra_t",
]

ENGINEERED_CATEGORICAL_FEATURES: List[str] = [
    "fase_grupo_t",
]

MODEL_NUMERIC_FEATURES: List[str] = (
    RAW_NUMERIC_INPUT_FEATURES + ENGINEERED_NUMERIC_FEATURES
)
# pedra_anterior_t is transformed into ordinal/delta/history numeric features inside the pipeline
MODEL_CATEGORICAL_FEATURES: List[str] = [
    "genero_t",
    "tipo_instituicao_t",
] + ENGINEERED_CATEGORICAL_FEATURES
ALL_MODEL_FEATURES: List[str] = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

# Optional features in the serving contract (nullable in MLflow signature & Pydantic)
OPTIONAL_RAW_INPUT_FEATURES: Tuple[str, ...] = (
    "ipp_t",
    "mat_t",
    "por_t",
    "ing_t",
    "num_av_t",
    "pedra_anterior_t",
)
OPTIONAL_MODEL_FEATURES: Tuple[str, ...] = (
    "ipp_t",
    "mat_t",
    "por_t",
    "ing_t",
    "num_av_t",
    "pedra_anterior_t",
    "pedra_anterior_ord_t",
    "delta_pedra_anterior_t",
)

# Explicit Data Leakage & PII Exclusion Matrix (enforced programmatically)
FORBIDDEN_LEAKAGE_AND_PII_COLUMNS: Dict[str, str] = {
    # Future cycle t+1 variables (temporal leakage)
    "inde_t1": "Target leakage: future INDE in cycle t+1",
    "pedra_t1": "Target leakage: future Pedra in cycle t+1",
    "ian_t1": "Target leakage: future indicator in cycle t+1",
    "ida_t1": "Target leakage: future indicator in cycle t+1",
    "ieg_t1": "Target leakage: future indicator in cycle t+1",
    "iaa_t1": "Target leakage: future indicator in cycle t+1",
    "ips_t1": "Target leakage: future indicator in cycle t+1",
    "ipp_t1": "Target leakage: future indicator in cycle t+1",
    "ipv_t1": "Target leakage: future indicator in cycle t+1",
    "defasagem_t1": "Target leakage: future lag in cycle t+1",
    "delta_inde_t1": "Target leakage: directly defines target",
    "fase_ord_t1": "Target leakage: future phase in cycle t+1",
    TARGET_COL: "Target variable itself",
    # Direct identifiers & PII
    "ra": "Direct student identifier (PII/memorization risk)",
    "student_uid": "Anonymized entity key (must only be used for GroupKFold, never feature)",
    "nome": "Student identifier / PII",
    "nome_anonimizado": "Student identifier",
    "data_de_nasc": "PII (date of birth)",
    # Post-evaluation council decisions & 100%-null columns in 2023-2025
    "atingiu_pv": "100% null in 2023-2025; post-evaluation label",
    "indicado": "100% null in 2023-2025; post-evaluation decision",
    "rec_psicologia": "100% null in 2023-2025",
    "rec_av1": "100% null in 2023-2025",
    "rec_av2": "100% null in 2023-2025",
    "rec_av3": "100% null in 2023-2025",
    "rec_av4": "100% null in 2023-2025",
    "destaque_ieg": "100% null in 2023-2025",
    "destaque_ida": "100% null in 2023-2025",
    "destaque_ipv": "100% null in 2023-2025",
    "cg": "100% null in 2023-2025; post-INDE ranking",
    "cf": "100% null in 2023-2025; post-INDE ranking",
    "ct": "100% null in 2023-2025; post-INDE ranking",
    # Administrative proxies / high cardinality / evaluator names (PII in 2025)
    "avaliador1": "Evaluator name (PII in 2025) / operational bias",
    "avaliador2": "Evaluator name (PII in 2025) / operational bias",
    "avaliador3": "Evaluator name (PII in 2025) / operational bias",
    "avaliador4": "Evaluator name (PII in 2025) / operational bias",
    "avaliador5": "Evaluator name (PII in 2025) / operational bias",
    "avaliador6": "Evaluator name (PII in 2025) / operational bias",
    "turma": "Non-stationary class code across years / proxy",
    "escola": "High-cardinality school name; replaced by tipo_instituicao_t",
    "ano_t": "Calendar year excluded from features to prevent temporal shortcutting",
    "ano_t1": "Future calendar year",
}


@dataclass(frozen=True)
class QualityGateConfig:
    """A priori Quality Gate criteria defined strictly on Dev/Val CV BEFORE touching OOT.

    Supports Gate v1 (legacy absolute PR-AUC floor) and Gate v2 (ADR-002:
    prevalence-invariant PR-AUC lift >= 1.90x + stricter +0.05 gain over baseline,
    formulated strictly on Dev/Val properties without inspecting OOT).
    """

    gate_version: str = "v2_adr002_prevalence_normalized"
    # Gate v1 legacy absolute floor (used when use_prevalence_normalized_pr_auc=False)
    min_pr_auc: float = 0.50
    # Gate v2 (ADR-002): prevalence-invariant lift floor + stricter baseline margin
    use_prevalence_normalized_pr_auc: bool = True
    min_pr_auc_lift_over_prevalence: float = 1.90
    min_pr_auc_gain_over_baseline: float = 0.05
    min_roc_auc: float = 0.72
    min_recall: float = 0.65
    max_brier_score: float = 0.22
    max_failed_data_quality_checks: int = 0
    min_executed_data_quality_checks: int = 1
    # Cost-sensitive threshold optimization: FN costs 3x FP
    fn_cost_weight: float = 3.0
    fp_cost_weight: float = 1.0
    # Priority tier thresholds for pedagogical triage (communicating uncertainty)
    tier_high_risk_margin: float = 0.15  # >= threshold + 0.15 -> Alta Prioridade
    tier_watch_margin: float = 0.10      # [threshold - 0.10, threshold) -> Atenção Preventiva


GATE_V1_LEGACY_CONFIG = QualityGateConfig(
    gate_version="v1_initial_absolute_pr_auc",
    min_pr_auc=0.50,
    use_prevalence_normalized_pr_auc=False,
    min_pr_auc_gain_over_baseline=0.02,
)

GATE_V2_ADR002_CONFIG = QualityGateConfig(
    gate_version="v2_adr002_prevalence_normalized",
    min_pr_auc=0.50,
    use_prevalence_normalized_pr_auc=True,
    min_pr_auc_lift_over_prevalence=1.90,
    min_pr_auc_gain_over_baseline=0.05,
)

LOCAL_MODEL_NAME = "passos_magicos_risco_t1"


@dataclass(frozen=True)
class PathConfig:
    """Resolved local/Databricks paths for reproducible execution."""

    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    artifacts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")
    local_lakehouse_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "artifacts" / "local_lakehouse"
    )
    mlflow_tracking_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "mlruns")

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.local_lakehouse_dir.mkdir(parents=True, exist_ok=True)
        self.mlflow_tracking_dir.mkdir(parents=True, exist_ok=True)


def is_databricks() -> bool:
    """Detect whether code is executing inside a Databricks runtime (Classic or Serverless)."""
    falsy = {"", "0", "false", "no"}
    databricks_env_keys = (
        "DATABRICKS_RUNTIME_VERSION",
        "DATABRICKS_SERVERLESS_COMPUTE_ID",
        "SPARK_CONNECT_MODE_ENABLED",
        "IS_SERVERLESS",
        "DB_IS_DRIVER",
    )
    for key in databricks_env_keys:
        val = os.environ.get(key, "").strip().lower()
        if val and val not in falsy:
            return True
    return Path("/databricks").exists()


def format_repo_relative_path(
    path: str | Path, project_root: Path | None = None
) -> str:
    """Format path relative to project_root when inside it, preventing local home path leaks."""
    root = (project_root or PROJECT_ROOT).resolve()
    p = Path(path).resolve()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name


def resolve_xlsx_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the PEDE Excel file path without hardcoding credentials or failing silently."""
    candidates = ([str(explicit_path)] if explicit_path else []) + DEFAULT_XLSX_CANDIDATES
    for cand in candidates:
        if cand:
            p = Path(cand)
            if p.is_file():
                return p
    raise FileNotFoundError(
        "Arquivo 'BASE DE DADOS PEDE - DATATHON.xlsx' não encontrado. "
        "Defina a variável de ambiente PEDE_XLSX_PATH ou passe o caminho explicitamente."
    )
