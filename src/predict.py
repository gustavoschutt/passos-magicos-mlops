"""Model registration (Unity Catalog / MLflow Registry), Pydantic validation, and inference client.

Capabilities:
- Strict Pydantic v2 input contract (rejects missing fields, out-of-range values, wrong types,
  impossible combinations, and extra PII fields like 'nome' or 'ra').
- Gate-enforced registration to Unity Catalog (`workspace.passos_magicos.passos_magicos_risco_t1@champion`)
  or local MLflow Model Registry (`passos_magicos_risco_t1@champion`).
- Dual serving support:
  1. Databricks Model Serving REST endpoint (reads DATABRICKS_HOST / DATABRICKS_TOKEN from env only).
  2. Versioned `mlflow.pyfunc` inference (`models:/<name>@champion`) with identical feature engineering.
- Interpretable, responsible-AI outputs + automatic zero-PII telemetry logging.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.config import (
    ALL_MODEL_FEATURES,
    CHAMPION_ALIAS,
    LOCAL_MODEL_NAME,
    PathConfig,
    UC_MODEL_NAME,
    is_databricks,
)
from src.features import add_engineered_features
from src.monitoring import InferenceLogRecord, persist_inference_logs
from src.train import configure_mlflow

RESPONSIBLE_USE_DISCLAIMER = (
    "AVISO DE USO RESPONSÁVEL: Esta estimativa é um sinal probabilístico de apoio à triagem "
    "pedagógica baseado em associações históricas (não implica causalidade). Nunca deve ser "
    "utilizada como rótulo definitivo sobre o estudante ou decisão automatizada isolada; "
    "toda ação deve ser avaliada pela equipe psicopedagógica da Associação Passos Mágicos."
)

ALLOWED_GENEROS = ("Feminino", "Masculino")
ALLOWED_INSTITUICOES = (
    "Publica",
    "Privada_Bolsa_Parceria",
    "Privada_Outros",
    "Concluiu_EM_Univ",
    "Outros",
    "Nao_Informado",
)


class StudentCycleInput(BaseModel):
    """Strict input schema for end-of-cycle (t) student risk triage.

    Extra fields (including PII like 'nome', 'ra', 'data_de_nasc') are FORBIDDEN.
    """

    model_config = ConfigDict(extra="forbid", strict=False)

    inde_t: float = Field(..., ge=0.0, le=10.0, description="INDE consolidado no ciclo t [0, 10]")
    ian_t: float = Field(..., ge=0.0, le=10.0, description="Indicador de Adequação de Nível [0, 10]")
    ida_t: float = Field(..., ge=0.0, le=10.0, description="Indicador de Desempenho Acadêmico [0, 10]")
    ieg_t: float = Field(..., ge=0.0, le=10.0, description="Indicador de Engajamento [0, 10]")
    iaa_t: float = Field(..., ge=0.0, le=10.0, description="Indicador de Autoavaliação [0, 10]")
    ips_t: float = Field(..., ge=0.0, le=10.0, description="Indicador Psicossocial [0, 10]")
    ipp_t: Optional[float] = Field(None, ge=0.0, le=10.0, description="Indicador Psicopedagógico / ITP [0, 10]")
    ipv_t: float = Field(..., ge=0.0, le=10.0, description="Indicador de Ponto de Virada / OE [0, 10]")
    defasagem_t: float = Field(..., ge=-8.0, le=5.0, description="Defasagem = Fase Efetiva - Fase Ideal")
    idade_t: float = Field(..., ge=5.0, le=35.0, description="Idade do estudante em anos [5, 35]")
    tempo_passos_t: float = Field(..., ge=0.0, le=15.0, description="Anos de permanência na ONG [0, 15]")
    fase_ord_t: float = Field(..., ge=0.0, le=13.0, description="Fase harmonizada na escala 2025 (0=Alfa .. 11=Casa Mágica)")
    eh_casa_magica_t: Literal[0, 1] = Field(0, description="1 se Fase 11 (Casa Mágica), 0 caso contrário")
    mat_t: Optional[float] = Field(None, ge=0.0, le=10.0, description="Nota de Matemática [0, 10]")
    por_t: Optional[float] = Field(None, ge=0.0, le=10.0, description="Nota de Português [0, 10]")
    ing_t: Optional[float] = Field(None, ge=0.0, le=10.0, description="Nota de Inglês [0, 10] (opcional)")
    num_av_t: Optional[float] = Field(3.0, ge=0.0, le=10.0, description="Número de avaliações registradas")
    genero_t: Literal["Feminino", "Masculino"] = Field(..., description="Gênero normalizado")
    tipo_instituicao_t: Literal[
        "Publica",
        "Privada_Bolsa_Parceria",
        "Privada_Outros",
        "Concluiu_EM_Univ",
        "Outros",
        "Nao_Informado",
    ] = Field(..., description="Categoria da instituição de ensino")

    @field_validator(
        "inde_t", "ian_t", "ida_t", "ieg_t", "iaa_t", "ips_t", "ipp_t", "ipv_t",
        "defasagem_t", "idade_t", "tempo_passos_t", "fase_ord_t",
        "mat_t", "por_t", "ing_t", "num_av_t",
        mode="before",
    )
    @classmethod
    def reject_booleans_and_non_finite(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Valores booleanos não são aceitos em campos numéricos.")
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            raise ValueError("Valores NaN ou infinitos não são aceitos.")
        return v

    @model_validator(mode="after")
    def validate_logical_consistency(self) -> "StudentCycleInput":
        if self.tempo_passos_t > (self.idade_t - 3.0):
            raise ValueError(
                f"Inconsistência temporal: tempo_passos_t ({self.tempo_passos_t}) "
                f"não pode exceder idade_t - 3 ({self.idade_t - 3.0})."
            )
        return self


def get_registered_model_name() -> str:
    return UC_MODEL_NAME if is_databricks() else LOCAL_MODEL_NAME


def register_champion_model(
    training_summary: Dict[str, Any],
    path_config: Optional[PathConfig] = None,
    alias: str = CHAMPION_ALIAS,
) -> Dict[str, Any]:
    """Register validated model into Unity Catalog (Databricks) or local MLflow Registry.

    Strictly enforces Quality Gate approval before registration/promotion.
    """
    paths = path_config or PathConfig()
    paths.ensure_dirs()

    gate = training_summary.get("quality_gate", {})
    if not gate.get("approved", False):
        raise PermissionError(
            "PROMOÇÃO BLOQUEADA PELO QUALITY GATE: "
            + "; ".join(gate.get("reasons", ["Motivo não especificado"]))
        )

    configure_mlflow(
        experiment_name=training_summary.get(
            "experiment_name", "passos-magicos-risco-acompanhamento-t1"
        ),
        path_config=paths,
    )
    client = MlflowClient()
    run_id = training_summary["champion_run_id"]
    model_name = get_registered_model_name()
    model_uri = training_summary.get("champion_model_uri") or f"runs:/{run_id}/model"

    reg_version = mlflow.register_model(model_uri=model_uri, name=model_name)
    version_str = str(reg_version.version)

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=version_str,
    )
    client.set_model_version_tag(
        name=model_name,
        version=version_str,
        key="quality_gate_version",
        value=str(gate.get("gate_version", "unknown")),
    )
    client.set_model_version_tag(
        name=model_name,
        version=version_str,
        key="frozen_threshold",
        value=str(training_summary["frozen_threshold"]),
    )
    client.set_model_version_tag(
        name=model_name,
        version=version_str,
        key="champion_algorithm",
        value=str(training_summary["champion_model_name"]),
    )

    # Retrieve model signature from logged MLmodel metadata
    loaded_info = mlflow.models.get_model_info(f"models:/{model_name}@{alias}")
    input_schema = (
        loaded_info.signature.inputs.to_dict()
        if loaded_info.signature and loaded_info.signature.inputs
        else []
    )
    output_schema = (
        loaded_info.signature.outputs.to_dict()
        if loaded_info.signature and loaded_info.signature.outputs
        else []
    )

    raw_reg_uri = mlflow.get_registry_uri()
    if raw_reg_uri.startswith("sqlite:///"):
        clean_reg_uri = "sqlite:///mlflow.db"
    elif raw_reg_uri.startswith("file://"):
        clean_reg_uri = "file://mlruns"
    else:
        clean_reg_uri = raw_reg_uri

    evidence = {
        "registered_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": "databricks_unity_catalog" if is_databricks() else "local_mlflow_registry",
        "registry_uri": clean_reg_uri,
        "model_name": model_name,
        "version": version_str,
        "alias": alias,
        "alias_uri": f"models:/{model_name}@{alias}",
        "source_run_id": run_id,
        "source_model_uri": model_uri,
        "champion_algorithm": training_summary["champion_model_name"],
        "frozen_threshold": training_summary["frozen_threshold"],
        "quality_gate_version": gate.get("gate_version"),
        "quality_gate_approved": True,
        "input_schema_columns": len(input_schema),
        "input_schema": input_schema,
        "output_schema": output_schema,
    }
    (paths.artifacts_dir / "registry_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return evidence


def _extract_positive_proba(raw_preds: Any) -> np.ndarray:
    """Handle both 2D probability arrays [[p0, p1], ...] and 1D probability vectors."""
    arr = np.asarray(raw_preds, dtype=float)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.ravel()


def classify_priority_tier(
    prob: float,
    threshold: float,
    high_risk_threshold: float,
    watch_threshold: float,
) -> Dict[str, str]:
    """Map calibrated probability into actionable pedagogical triage tier."""
    if prob >= high_risk_threshold:
        return {
            "priority_tier": "Alta Prioridade",
            "recommended_action": (
                "Priorizar acolhimento psicopedagógico individualizado no início do ciclo "
                "e revisão de plano de estudos com educadores."
            ),
        }
    if prob >= threshold:
        return {
            "priority_tier": "Acompanhamento Prioritário",
            "recommended_action": (
                "Incluir na triagem preventiva da equipe psicopedagógica para verificar "
                "engajamento, defasagem e necessidade de reforço."
            ),
        }
    if prob >= watch_threshold:
        return {
            "priority_tier": "Atenção Preventiva",
            "recommended_action": (
                "Manter observação nas reuniões periódicas de conselho; acompanhar evolução "
                "de notas e entrega de atividades."
            ),
        }
    return {
        "priority_tier": "Monitoramento Regular",
        "recommended_action": (
            "Seguir acompanhamento pedagógico padrão da turma sem sinal imediato de risco elevado."
        ),
    }


def explain_individual_signals(
    engineered_row: pd.Series,
    ref_stats: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Highlight top student indicators deviating from reference medians (observable signals, NOT causality)."""
    num_stats = ref_stats.get("numeric_features", {})
    key_indicators = [
        ("inde_t", "INDE atual", True),
        ("ida_t", "Desempenho Acadêmico (IDA)", True),
        ("ieg_t", "Engajamento (IEG)", True),
        ("ipv_t", "Ponto de Virada / OE (IPV)", True),
        ("ips_t", "Indicador Psicossocial (IPS)", True),
        ("defasagem_t", "Defasagem escolar", True),
        ("gap_auto_desempenho_t", "Desalinhamento Autoavaliação vs. IDA", False),
    ]
    signals = []
    for col, label, higher_is_better in key_indicators:
        val = engineered_row.get(col)
        st = num_stats.get(col)
        if pd.isna(val) or not st or st.get("std", 0) == 0:
            continue
        z = (float(val) - float(st["mean"])) / float(st["std"])
        # Risk direction: if higher_is_better, negative z signals higher vulnerability
        risk_z = -z if higher_is_better else z
        direction = (
            "sinal_de_atencao"
            if risk_z > 0.35
            else ("sinal_favoravel" if risk_z < -0.35 else "proximo_da_media")
        )
        signals.append(
            {
                "indicator": col,
                "label": label,
                "student_value": round(float(val), 2),
                "reference_median": round(float(st["median"]), 2),
                "relative_z_risk": round(float(risk_z), 2),
                "interpretation": direction,
            }
        )
    signals.sort(key=lambda item: abs(item["relative_z_risk"]), reverse=True)
    return signals[:5]


class DatabricksServingClient:
    """REST client for Databricks Model Serving endpoints (zero hardcoded secrets)."""

    def __init__(
        self,
        endpoint_name: Optional[str] = None,
        host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.endpoint_name = endpoint_name or os.environ.get(
            "DATABRICKS_SERVING_ENDPOINT", "passos-magicos-risco-t1"
        )
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout_seconds = timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.host and self.token and self.endpoint_name)

    def predict_dataframe(self, feature_df: pd.DataFrame) -> np.ndarray:
        if not self.is_configured:
            raise RuntimeError(
                "Endpoint REST Databricks não configurado (defina DATABRICKS_HOST, "
                "DATABRICKS_TOKEN e DATABRICKS_SERVING_ENDPOINT via variáveis de ambiente)."
            )
        url = f"{self.host}/serving-endpoints/{self.endpoint_name}/invocations"
        payload = {
            "dataframe_split": {
                "columns": list(feature_df.columns),
                "data": feature_df.replace({np.nan: None}).values.tolist(),
            }
        }
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Falha na chamada ao Databricks Model Serving ({url}): {exc}") from exc

        preds = body.get("predictions", body)
        return _extract_positive_proba(preds)


class PassosMagicosPredictor:
    """Production inference engine loading @champion from MLflow Registry (or Databricks REST)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        alias: str = CHAMPION_ALIAS,
        path_config: Optional[PathConfig] = None,
        use_databricks_rest: bool = False,
        spark: Any = None,
    ) -> None:
        self.paths = path_config or PathConfig()
        self.model_name = model_name or get_registered_model_name()
        self.alias = alias
        self.spark = spark
        self.use_databricks_rest = use_databricks_rest

        meta_path = self.paths.artifacts_dir / "model_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Metadados do modelo não encontrados em {meta_path}. Execute o treinamento primeiro."
            )
        self.metadata: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.threshold: float = float(self.metadata["frozen_threshold"])
        self.high_risk_threshold: float = float(self.metadata["tier_high_risk_threshold"])
        self.watch_threshold: float = float(self.metadata["tier_watch_threshold"])

        ref_path = self.paths.artifacts_dir / "reference_feature_stats.json"
        self.reference_stats: Dict[str, Any] = (
            json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else {}
        )

        self.serving_client: Optional[DatabricksServingClient] = None
        self.pyfunc_model: Any = None
        self.sklearn_fallback_model: Any = None
        self.model_version: str = "unknown"
        self.inference_backend: str = "mlflow_registry_pyfunc"

        if use_databricks_rest:
            self.serving_client = DatabricksServingClient()
            if not self.serving_client.is_configured:
                raise RuntimeError(
                    "Modo REST Databricks solicitado sem DATABRICKS_HOST/DATABRICKS_TOKEN configurados."
                )
            self.inference_backend = "databricks_model_serving_rest"
            self.model_version = f"endpoint:{self.serving_client.endpoint_name}"
        else:
            try:
                configure_mlflow(path_config=self.paths)
                client = MlflowClient()
                mv = client.get_model_version_by_alias(name=self.model_name, alias=self.alias)
                self.model_version = str(mv.version)
                self.pyfunc_model = mlflow.pyfunc.load_model(
                    f"models:/{self.model_name}@{self.alias}"
                )
            except (MlflowException, OSError, FileNotFoundError) as reg_exc:
                joblib_path = self.paths.artifacts_dir / "champion_model.joblib"
                if (
                    not is_databricks()
                    and joblib_path.is_file()
                    and bool(self.metadata.get("quality_gate_approved", False))
                ):
                    self.sklearn_fallback_model = joblib.load(joblib_path)
                    run_short = str(self.metadata.get("champion_run_id", "local"))[:8]
                    self.model_version = f"bundle:{run_short}"
                    self.inference_backend = "local_joblib_bundle_fallback"
                else:
                    raise reg_exc

    def prepare_features(self, validated_inputs: List[StudentCycleInput]) -> pd.DataFrame:
        raw_df = pd.DataFrame([item.model_dump() for item in validated_inputs])
        # Ensure float64 for optional numeric columns that may arrive as None
        for col in (
            "inde_t", "ian_t", "ida_t", "ieg_t", "iaa_t", "ips_t", "ipp_t", "ipv_t",
            "defasagem_t", "idade_t", "tempo_passos_t", "fase_ord_t",
            "mat_t", "por_t", "ing_t", "num_av_t",
        ):
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce").astype("float64")
        eng_df = add_engineered_features(raw_df)
        return eng_df[ALL_MODEL_FEATURES].copy()

    def predict_proba_features(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Score an already-engineered feature DataFrame (used by drift monitoring too)."""
        X = feature_df[ALL_MODEL_FEATURES].copy()
        if self.use_databricks_rest and self.serving_client is not None:
            return self.serving_client.predict_dataframe(X)
        if self.pyfunc_model is not None:
            raw_preds = self.pyfunc_model.predict(X)
            return _extract_positive_proba(raw_preds)
        if self.sklearn_fallback_model is not None:
            raw_preds = self.sklearn_fallback_model.predict_proba(X)
            return _extract_positive_proba(raw_preds)
        raise RuntimeError("Nenhum backend de inferência inicializado.")

    def predict_single(
        self,
        raw_payload: Dict[str, Any],
        log_telemetry: bool = True,
    ) -> Dict[str, Any]:
        """Validate a single raw dict payload, score with @champion, log telemetry (zero PII)."""
        req_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        ts_utc = dt.datetime.now(dt.timezone.utc).isoformat()

        try:
            validated = StudentCycleInput.model_validate(raw_payload)
        except ValidationError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            clean_errors = [
                {
                    "field": ".".join(str(loc) for loc in err["loc"]),
                    "message": err["msg"],
                    "error_type": err["type"],
                }
                for err in exc.errors()
            ]
            if log_telemetry:
                persist_inference_logs(
                    [
                        InferenceLogRecord(
                            request_id=req_id,
                            timestamp_utc=ts_utc,
                            model_name=self.model_name,
                            model_version=self.model_version,
                            model_alias=self.alias,
                            inference_backend=self.inference_backend,
                            status="validation_error",
                            latency_ms=latency_ms,
                            error_summary=f"{len(clean_errors)} validation error(s): "
                            + ", ".join(e["field"] for e in clean_errors[:5]),
                        )
                    ],
                    path_config=self.paths,
                    spark=self.spark,
                )
            return {
                "status": "validation_error",
                "request_id": req_id,
                "message": "Entrada rejeitada pelo contrato de validação Pydantic.",
                "errors": clean_errors,
            }

        feature_df = self.prepare_features([validated])
        prob = float(self.predict_proba_features(feature_df)[0])
        flagged = bool(prob >= self.threshold)
        tier_info = classify_priority_tier(
            prob,
            threshold=self.threshold,
            high_risk_threshold=self.high_risk_threshold,
            watch_threshold=self.watch_threshold,
        )
        signals = explain_individual_signals(feature_df.iloc[0], self.reference_stats)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if log_telemetry:
            persist_inference_logs(
                [
                    InferenceLogRecord(
                        request_id=req_id,
                        timestamp_utc=ts_utc,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        model_alias=self.alias,
                        inference_backend=self.inference_backend,
                        status="ok",
                        latency_ms=latency_ms,
                        risk_probability=round(prob, 4),
                        flagged_for_triage=flagged,
                        priority_tier=tier_info["priority_tier"],
                        inde_t=float(validated.inde_t),
                        ida_t=float(validated.ida_t),
                        ieg_t=float(validated.ieg_t),
                        ipv_t=float(validated.ipv_t),
                        fase_grupo_t=str(feature_df["fase_grupo_t"].iloc[0]),
                        tipo_instituicao_t=str(validated.tipo_instituicao_t),
                    )
                ],
                path_config=self.paths,
                spark=self.spark,
            )

        return {
            "status": "ok",
            "request_id": req_id,
            "timestamp_utc": ts_utc,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_alias": self.alias,
            "inference_backend": self.inference_backend,
            "latency_ms": latency_ms,
            "risk_probability": round(prob, 4),
            "threshold_applied": self.threshold,
            "flagged_for_triage": flagged,
            "priority_tier": tier_info["priority_tier"],
            "recommended_action": tier_info["recommended_action"],
            "top_contributing_signals": signals,
            "responsible_use_disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        }


def get_synthetic_demo_payloads() -> Dict[str, Dict[str, Any]]:
    """Synthetic (zero-PII) valid & invalid payloads for reproducible demos and tests."""
    valid_high_risk = {
        "inde_t": 5.35,
        "ian_t": 5.0,
        "ida_t": 4.2,
        "ieg_t": 5.8,
        "iaa_t": 7.5,
        "ips_t": 5.0,
        "ipp_t": 5.5,
        "ipv_t": 5.6,
        "defasagem_t": -2.0,
        "idade_t": 14.0,
        "tempo_passos_t": 1.0,
        "fase_ord_t": 5.0,
        "eh_casa_magica_t": 0,
        "mat_t": 3.8,
        "por_t": 4.6,
        "ing_t": None,
        "num_av_t": 3.0,
        "genero_t": "Masculino",
        "tipo_instituicao_t": "Publica",
    }
    valid_watch = {
        "inde_t": 6.85,
        "ian_t": 5.0,
        "ida_t": 6.2,
        "ieg_t": 8.0,
        "iaa_t": 8.5,
        "ips_t": 6.8,
        "ipp_t": 7.0,
        "ipv_t": 7.1,
        "defasagem_t": -1.0,
        "idade_t": 12.0,
        "tempo_passos_t": 2.0,
        "fase_ord_t": 4.0,
        "eh_casa_magica_t": 0,
        "mat_t": 6.0,
        "por_t": 6.4,
        "ing_t": None,
        "num_av_t": 3.0,
        "genero_t": "Feminino",
        "tipo_instituicao_t": "Publica",
    }
    valid_stable = {
        "inde_t": 8.65,
        "ian_t": 10.0,
        "ida_t": 8.4,
        "ieg_t": 9.4,
        "iaa_t": 9.0,
        "ips_t": 8.1,
        "ipp_t": 8.5,
        "ipv_t": 8.6,
        "defasagem_t": 0.0,
        "idade_t": 15.0,
        "tempo_passos_t": 4.0,
        "fase_ord_t": 8.0,
        "eh_casa_magica_t": 0,
        "mat_t": 8.5,
        "por_t": 8.3,
        "ing_t": 8.4,
        "num_av_t": 4.0,
        "genero_t": "Feminino",
        "tipo_instituicao_t": "Privada_Bolsa_Parceria",
    }
    invalid_missing_field = {k: v for k, v in valid_watch.items() if k != "inde_t"}
    invalid_out_of_range = {**valid_watch, "inde_t": 14.5, "ida_t": -2.0}
    invalid_wrong_type = {**valid_watch, "ieg_t": "muito_alto", "idade_t": True}
    invalid_pii_extra_field = {
        **valid_watch,
        "nome": "Aluno-Teste-PII",
        "ra": "RA-999",
    }
    invalid_impossible_tenure = {
        **valid_watch,
        "idade_t": 8.0,
        "tempo_passos_t": 7.0,
    }
    invalid_pii_and_tenure = {
        **valid_watch,
        "idade_t": 8.0,
        "tempo_passos_t": 7.0,
        "nome": "Aluno-Teste-PII",
    }
    return {
        "valid_high_risk": valid_high_risk,
        "valid_watch": valid_watch,
        "valid_stable": valid_stable,
        "invalid_missing_field": invalid_missing_field,
        "invalid_out_of_range": invalid_out_of_range,
        "invalid_wrong_type": invalid_wrong_type,
        "invalid_pii_extra_field": invalid_pii_extra_field,
        "invalid_impossible_tenure": invalid_impossible_tenure,
        "invalid_pii_and_tenure": invalid_pii_and_tenure,
    }
