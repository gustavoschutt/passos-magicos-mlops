"""Model registration (Unity Catalog / MLflow Registry), Pydantic validation, and inference client.

Capabilities:
- Strict Pydantic v2 input contract (rejects missing fields, out-of-range values, wrong types,
  impossible combinations, and extra PII fields like 'nome' or 'ra').
- Gate-enforced registration to Unity Catalog (`workspace.passos_magicos.passos_magicos_risco_t1@champion`)
  or local MLflow Model Registry (`passos_magicos_risco_t1@champion`) with governance descriptions.
- Zero training-serving skew: registered PyFunc model accepts the exact 19 raw input columns
  (`RAW_INPUT_FEATURES`) and executes validation + `FeatureEngineeringTransformer` internally.
- Model-faithful local explainability via single-feature counterfactual perturbation (`delta_prob`)
  against Dev reference medians/modes (100% consistent with actual `predict_proba` behavior).
- Complete zero-PII telemetry logging across all 12 monitored drift features + 4 categoricals.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import ValidationError

from src.config import (
    CHAMPION_ALIAS,
    LOCAL_MODEL_NAME,
    PathConfig,
    RAW_INPUT_FEATURES,
    UC_MODEL_NAME,
    is_databricks,
)
from src.features import add_engineered_features
from src.monitoring import InferenceLogRecord, persist_inference_logs
from src.serving_model import (
    ALLOWED_GENEROS,
    ALLOWED_INSTITUICOES,
    ALLOWED_PEDRAS,
    StudentCycleInput,
    coerce_raw_input_dataframe,
    format_validation_errors,
)
from src.train import configure_mlflow

RESPONSIBLE_USE_DISCLAIMER = (
    "AVISO DE USO RESPONSÁVEL: Esta estimativa é um sinal probabilístico de apoio à triagem "
    "pedagógica baseado em associações históricas (não implica causalidade). Nunca deve ser "
    "utilizada como rótulo definitivo sobre o estudante ou decisão automatizada isolada; "
    "toda ação deve ser avaliada pela equipe psicopedagógica da Associação Passos Mágicos."
)

FEATURE_DISPLAY_LABELS: Dict[str, str] = {
    "inde_t": "INDE atual",
    "ian_t": "Adequação de Nível (IAN)",
    "ida_t": "Desempenho Acadêmico (IDA)",
    "ieg_t": "Engajamento (IEG)",
    "iaa_t": "Autoavaliação (IAA)",
    "ips_t": "Indicador Psicossocial (IPS)",
    "ipp_t": "Indicador Psicopedagógico (IPP/ITP)",
    "ipv_t": "Ponto de Virada / OE (IPV)",
    "defasagem_t": "Defasagem escolar",
    "idade_t": "Idade do estudante",
    "tempo_passos_t": "Tempo na Passos Mágicos",
    "fase_ord_t": "Fase harmonizada",
    "mat_t": "Nota Matemática",
    "por_t": "Nota Português",
    "ing_t": "Nota Inglês",
    "num_av_t": "Nº de avaliações",
    "genero_t": "Gênero",
    "tipo_instituicao_t": "Instituição de ensino",
    "pedra_anterior_t": "Pedra no ciclo anterior (t-1)",
}


def get_registered_model_name() -> str:
    return UC_MODEL_NAME if is_databricks() else LOCAL_MODEL_NAME


def register_champion_model(
    training_summary: Dict[str, Any],
    path_config: Optional[PathConfig] = None,
    alias: str = CHAMPION_ALIAS,
) -> Dict[str, Any]:
    """Register validated model into Unity Catalog (Databricks) or local MLflow Registry.

    Strictly enforces Quality Gate approval before registration/promotion and attaches
    governance descriptions and tags.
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
    client.set_model_version_tag(
        name=model_name,
        version=version_str,
        key="embedded_feature_engineering",
        value="true",
    )

    # Governance descriptions (BAIXO-02)
    try:
        client.update_registered_model(
            name=model_name,
            description=(
                "Modelo preditivo longitudinal (ciclo t -> t+1) de apoio à triagem psicopedagógica "
                "da Associação Passos Mágicos (Datathon Fase 5 FIAP). Contrato bruto de 19 colunas "
                "com validação Pydantic e feature engineering embutidos (zero PII, zero skew)."
            ),
        )
        oot = training_summary.get("oot_test_metrics_2024_2025") or {}
        client.update_model_version(
            name=model_name,
            version=version_str,
            description=(
                f"Versão v{version_str} ({training_summary['champion_model_name']}, "
                f"threshold={training_summary['frozen_threshold']}, "
                f"gate={gate.get('gate_version')}). "
                f"OOT 2024->2025: PR-AUC={oot.get('oot_pr_auc', 0.0):.4f}, "
                f"ROC-AUC={oot.get('oot_roc_auc', 0.0):.4f}, Recall={oot.get('oot_recall', 0.0):.4f}."
            ),
        )
    except Exception:
        pass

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
        "embedded_feature_engineering": True,
        "embedded_pydantic_validation": True,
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
    raw_row_df: pd.DataFrame,
    ref_stats: Dict[str, Any],
    predict_proba_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
    base_probability: Optional[float] = None,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Model-faithful local feature attribution via single-feature reference counterfactuals.

    For each observed raw input feature j, replaces ONLY feature j with the Dev reference
    median (numeric) or mode (categorical) while keeping all other features fixed, and
    evaluates the actual model pipeline:
        delta_probability = P(x) - P(x_{j <- ref_j})
    Positive delta means the student's observed value pushes the model's estimated risk UP
    ('aumenta_risco'); negative delta pushes risk DOWN ('reduz_risco').
    """
    num_stats = ref_stats.get("numeric_features", {})
    cat_stats = ref_stats.get("categorical_features", {})

    if isinstance(raw_row_df, pd.Series):
        raw_df = pd.DataFrame([raw_row_df.to_dict()])
    else:
        raw_df = raw_row_df.reset_index(drop=True).iloc[[0]].copy()

    if predict_proba_fn is None:
        # Lightweight deterministic fallback when called in isolation without a model
        signals: List[Dict[str, Any]] = []
        row = raw_df.iloc[0]
        for col in ("inde_t", "ida_t", "ieg_t", "ipv_t", "ips_t", "defasagem_t"):
            val = row.get(col)
            st = num_stats.get(col)
            if pd.isna(val) or not st:
                continue
            med = float(st["median"])
            diff = float(val) - med
            direction = (
                "aumenta_risco"
                if diff < -0.25
                else ("reduz_risco" if diff > 0.25 else "efeito_neutro")
            )
            signals.append(
                {
                    "indicator": col,
                    "label": FEATURE_DISPLAY_LABELS.get(col, col),
                    "student_value": round(float(val), 2),
                    "reference_baseline": round(med, 2),
                    "delta_probability": 0.0,
                    "delta_pp": 0.0,
                    "interpretation": direction,
                }
            )
        return signals[:top_k]

    p_base = (
        float(base_probability)
        if base_probability is not None
        else float(predict_proba_fn(raw_df)[0])
    )

    candidate_cols: List[str] = []
    baselines: List[Any] = []
    student_vals: List[Any] = []
    cf_rows: List[Dict[str, Any]] = []
    base_dict = raw_df.iloc[0].to_dict()

    for col in RAW_INPUT_FEATURES:
        val = base_dict.get(col)
        if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
            continue
        if col in num_stats:
            ref_val: Any = float(num_stats[col]["median"])
            if abs(float(val) - ref_val) < 1e-9:
                continue
            cf = dict(base_dict)
            cf[col] = ref_val
            # Keep logical consistency when perturbing idade_t / tempo_passos_t
            if col == "idade_t" and float(cf["tempo_passos_t"]) > (ref_val - 3.0):
                continue
            if col == "tempo_passos_t" and ref_val > (float(cf["idade_t"]) - 3.0):
                continue
            candidate_cols.append(col)
            baselines.append(round(ref_val, 2))
            student_vals.append(round(float(val), 2))
            cf_rows.append(cf)
        elif col in cat_stats and cat_stats[col]:
            mode_val = max(cat_stats[col].items(), key=lambda kv: kv[1])[0]
            if mode_val == "MISSING" or str(val) == mode_val:
                continue
            cf = dict(base_dict)
            cf[col] = mode_val
            candidate_cols.append(col)
            baselines.append(str(mode_val))
            student_vals.append(str(val))
            cf_rows.append(cf)

    if not cf_rows:
        return []

    cf_df = coerce_raw_input_dataframe(pd.DataFrame(cf_rows))
    cf_probs = predict_proba_fn(cf_df)

    signals = []
    for col, s_val, ref_b, cf_p in zip(candidate_cols, student_vals, baselines, cf_probs):
        delta = float(p_base - float(cf_p))
        if delta > 0.005:
            interp = "aumenta_risco"
        elif delta < -0.005:
            interp = "reduz_risco"
        else:
            interp = "efeito_neutro"
        signals.append(
            {
                "indicator": col,
                "label": FEATURE_DISPLAY_LABELS.get(col, col),
                "student_value": s_val,
                "reference_baseline": ref_b,
                "delta_probability": round(delta, 4),
                "delta_pp": round(delta * 100.0, 2),
                "interpretation": interp,
            }
        )

    signals.sort(key=lambda item: abs(item["delta_probability"]), reverse=True)
    return signals[:top_k]


class DatabricksServingClient:
    """REST client for Databricks Model Serving endpoints (zero hardcoded secrets)."""

    def __init__(
        self,
        endpoint_name: Optional[str] = None,
        host: Optional[str] = None,
        token: Optional[str] = None,
        timeout_seconds: float = 30.0,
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
        raw_df = coerce_raw_input_dataframe(feature_df)
        url = f"{self.host}/serving-endpoints/{self.endpoint_name}/invocations"
        payload = {
            "dataframe_split": {
                "columns": list(raw_df.columns),
                "data": raw_df.replace({np.nan: None}).values.tolist(),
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
        """Prepare clean 19-column raw DataFrame (feature engineering runs inside the model)."""
        raw_df = pd.DataFrame([item.model_dump() for item in validated_inputs])
        return coerce_raw_input_dataframe(raw_df)

    def predict_proba_features(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Score a raw or Gold DataFrame through the skew-free served model."""
        X_raw = coerce_raw_input_dataframe(feature_df)
        if self.use_databricks_rest and self.serving_client is not None:
            return self.serving_client.predict_dataframe(X_raw)
        if self.pyfunc_model is not None:
            raw_preds = self.pyfunc_model.predict(X_raw)
            return _extract_positive_proba(raw_preds)
        if self.sklearn_fallback_model is not None:
            raw_preds = self.sklearn_fallback_model.predict_proba(X_raw)
            return _extract_positive_proba(raw_preds)
        raise RuntimeError("Nenhum backend de inferência inicializado.")

    def predict_single(
        self,
        raw_payload: Dict[str, Any],
        log_telemetry: bool = True,
    ) -> Dict[str, Any]:
        """Validate a single raw dict payload, score with @champion, log complete zero-PII telemetry."""
        req_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        ts_utc = dt.datetime.now(dt.timezone.utc).isoformat()

        try:
            validated = StudentCycleInput.model_validate(raw_payload)
        except ValidationError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            clean_errors = format_validation_errors(exc)
            err_labels = [
                f"{e['field']} ({e['message'][:60]})" if e["field"] == "model_validator" else e["field"]
                for e in clean_errors[:5]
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
                            + ", ".join(err_labels),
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

        raw_df = self.prepare_features([validated])
        eng_df = add_engineered_features(raw_df)
        prob = float(self.predict_proba_features(raw_df)[0])
        flagged = bool(prob >= self.threshold)
        tier_info = classify_priority_tier(
            prob,
            threshold=self.threshold,
            high_risk_threshold=self.high_risk_threshold,
            watch_threshold=self.watch_threshold,
        )
        signals = explain_individual_signals(
            raw_row_df=raw_df,
            ref_stats=self.reference_stats,
            predict_proba_fn=self.predict_proba_features,
            base_probability=prob,
        )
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
                        iaa_t=float(validated.iaa_t),
                        ips_t=float(validated.ips_t),
                        ipp_t=float(validated.ipp_t) if validated.ipp_t is not None else None,
                        ipv_t=float(validated.ipv_t),
                        ian_t=float(validated.ian_t),
                        defasagem_t=float(validated.defasagem_t),
                        idade_t=float(validated.idade_t),
                        tempo_passos_t=float(validated.tempo_passos_t),
                        fase_ord_t=float(validated.fase_ord_t),
                        fase_grupo_t=str(eng_df["fase_grupo_t"].iloc[0]),
                        tipo_instituicao_t=str(validated.tipo_instituicao_t),
                        genero_t=str(validated.genero_t),
                        pedra_anterior_t=validated.pedra_anterior_t,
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
        "mat_t": 3.8,
        "por_t": 4.6,
        "ing_t": None,
        "num_av_t": 3.0,
        "genero_t": "Masculino",
        "tipo_instituicao_t": "Publica",
        "pedra_anterior_t": "Ágata",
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
        "mat_t": 6.0,
        "por_t": 6.4,
        "ing_t": None,
        "num_av_t": 3.0,
        "genero_t": "Feminino",
        "tipo_instituicao_t": "Publica",
        "pedra_anterior_t": "Ametista",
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
        "mat_t": 8.5,
        "por_t": 8.3,
        "ing_t": 8.4,
        "num_av_t": 4.0,
        "genero_t": "Feminino",
        "tipo_instituicao_t": "Privada_Bolsa_Parceria",
        "pedra_anterior_t": "Topázio",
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
