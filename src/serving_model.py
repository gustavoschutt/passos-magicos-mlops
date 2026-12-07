"""Pydantic input contract, group-aware calibrator, and skew-free MLflow PyFunc wrapper.

Keeping these core classes in a dedicated leaf module avoids circular imports between
`src.train` and `src.predict` and ensures clean serialization via `code_paths=["src"]`
inside Databricks Model Serving containers.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

import mlflow.pyfunc
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from src.config import RAW_INPUT_FEATURES, RAW_NUMERIC_INPUT_FEATURES

ALLOWED_GENEROS = ("Feminino", "Masculino")
ALLOWED_PEDRAS = ("Quartzo", "Ágata", "Ametista", "Topázio")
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
    # Optional metadata field kept for backward compatibility (excluded from model features due to 0 variance in Dev)
    eh_casa_magica_t: Optional[Literal[0, 1]] = Field(
        None, description="Metadado informativo: 1 se Fase 11 (Casa Mágica), 0 caso contrário"
    )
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
    pedra_anterior_t: Optional[Literal["Quartzo", "Ágata", "Ametista", "Topázio"]] = Field(
        None,
        description="Pedra obtida no ciclo anterior (t-1), opcional para alunos ingressantes",
    )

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

    @field_validator("pedra_anterior_t", mode="before")
    @classmethod
    def normalize_optional_pedra(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, float) and np.isnan(v):
            return None
        if isinstance(v, str):
            s = v.strip()
            if s == "" or s.lower() in {"nan", "none", "null", "sem histórico (ingressante)"}:
                return None
            if s == "Agata":
                return "Ágata"
            if s == "Topazio":
                return "Topázio"
            return s
        return v

    @model_validator(mode="after")
    def validate_logical_consistency(self) -> "StudentCycleInput":
        if self.tempo_passos_t > (self.idade_t - 3.0):
            raise ValueError(
                f"Inconsistência temporal: tempo_passos_t ({self.tempo_passos_t}) "
                f"não pode exceder idade_t - 3 ({self.idade_t - 3.0})."
            )
        return self


def format_validation_errors(exc: ValidationError) -> list[Dict[str, str]]:
    """Format Pydantic v2 errors cleanly, including model-level validators where loc == ()."""
    clean_errors = []
    for err in exc.errors():
        loc_parts = [str(loc) for loc in err["loc"]]
        field_name = ".".join(loc_parts) if loc_parts else "model_validator"
        clean_errors.append(
            {
                "field": field_name,
                "message": err["msg"],
                "error_type": err["type"],
            }
        )
    return clean_errors


def coerce_raw_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw DataFrame onto the exact 19-column serving contract."""
    out = df.copy()
    for col in RAW_NUMERIC_INPUT_FEATURES:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if "pedra_anterior_t" not in out.columns:
        out["pedra_anterior_t"] = None
    out["pedra_anterior_t"] = out["pedra_anterior_t"].map(
        lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)
    )
    return out[RAW_INPUT_FEATURES].copy()


class GroupCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Group-aware probability calibration preventing multi-year student leakage inside CV folds."""

    def __init__(
        self,
        estimator: Any,
        method: str = "sigmoid",
        n_splits: int = 5,
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.n_splits = n_splits

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> "GroupCalibratedClassifier":
        if groups is not None and len(np.unique(groups)) >= self.n_splits:
            sgkf = StratifiedGroupKFold(n_splits=self.n_splits)
            cv_splits = list(sgkf.split(X, y, groups))
            self.calibrator_ = CalibratedClassifierCV(
                estimator=clone(self.estimator),
                method=self.method,
                cv=cv_splits,
            )
        else:
            self.calibrator_ = CalibratedClassifierCV(
                estimator=clone(self.estimator),
                method=self.method,
                cv=self.n_splits,
            )
        self.calibrator_.fit(X, y)
        self.classes_ = self.calibrator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator_.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator_.predict(X)


class PassosMagicosServingModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc wrapper enforcing Pydantic validation + embedded feature engineering on REST & pyfunc.

    Eliminates training-serving skew: callers send the exact 19 raw cycle-t features
    (`RAW_INPUT_FEATURES`); validation and `FeatureEngineeringTransformer` run inside the model.
    """

    def __init__(self, pipeline: Any, frozen_threshold: float) -> None:
        self.pipeline = pipeline
        self.frozen_threshold = float(frozen_threshold)

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)

        validated_records = []
        for idx, rec in enumerate(model_input.to_dict(orient="records")):
            clean_rec: Dict[str, Any] = {}
            for k, v in rec.items():
                if v is None:
                    clean_rec[k] = None
                elif isinstance(v, (float, np.floating)) and np.isnan(v):
                    # Optional nullable columns arrive as NaN in pandas DataFrames -> convert to None
                    if k in ("ipp_t", "mat_t", "por_t", "ing_t", "num_av_t", "pedra_anterior_t", "eh_casa_magica_t"):
                        clean_rec[k] = None
                    else:
                        clean_rec[k] = float(v)
                else:
                    clean_rec[k] = v
            try:
                parsed = StudentCycleInput.model_validate(clean_rec)
            except ValidationError as exc:
                errs = format_validation_errors(exc)
                summary = "; ".join(f"{e['field']}: {e['message']}" for e in errs[:5])
                raise ValueError(f"Row {idx} rejected by StudentCycleInput contract: {summary}") from exc
            validated_records.append(parsed.model_dump())

        raw_df = coerce_raw_input_dataframe(pd.DataFrame(validated_records))
        return np.asarray(self.pipeline.predict_proba(raw_df), dtype=float)
