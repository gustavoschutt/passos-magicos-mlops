"""Unit tests for Pydantic input validation contract (valid vs invalid payloads & PII rejection)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.predict import StudentCycleInput, get_synthetic_demo_payloads


def test_valid_synthetic_profiles_pass_pydantic_validation() -> None:
    payloads = get_synthetic_demo_payloads()
    for key in ("valid_high_risk", "valid_watch", "valid_stable"):
        parsed = StudentCycleInput.model_validate(payloads[key])
        assert 0.0 <= parsed.inde_t <= 10.0
        assert parsed.genero_t in ("Feminino", "Masculino")


def test_missing_required_field_is_rejected() -> None:
    payload = get_synthetic_demo_payloads()["invalid_missing_field"]
    with pytest.raises(ValidationError) as exc_info:
        StudentCycleInput.model_validate(payload)
    error_fields = {".".join(str(x) for x in e["loc"]) for e in exc_info.value.errors()}
    assert "inde_t" in error_fields


def test_out_of_range_indicators_are_rejected() -> None:
    payload = get_synthetic_demo_payloads()["invalid_out_of_range"]
    with pytest.raises(ValidationError) as exc_info:
        StudentCycleInput.model_validate(payload)
    error_fields = {".".join(str(x) for x in e["loc"]) for e in exc_info.value.errors()}
    assert "inde_t" in error_fields
    assert "ida_t" in error_fields


def test_wrong_types_and_booleans_are_rejected() -> None:
    payload = get_synthetic_demo_payloads()["invalid_wrong_type"]
    with pytest.raises(ValidationError) as exc_info:
        StudentCycleInput.model_validate(payload)
    error_fields = {".".join(str(x) for x in e["loc"]) for e in exc_info.value.errors()}
    assert "ieg_t" in error_fields
    assert "idade_t" in error_fields


def test_pii_extra_field_and_impossible_tenure_are_rejected() -> None:
    payload = get_synthetic_demo_payloads()["invalid_pii_and_tenure"]
    with pytest.raises(ValidationError) as exc_info:
        StudentCycleInput.model_validate(payload)
    messages = str(exc_info.value)
    assert "nome" in messages


def test_impossible_tenure_without_pii_is_rejected() -> None:
    base = get_synthetic_demo_payloads()["valid_watch"]
    bad = {**base, "idade_t": 8.0, "tempo_passos_t": 7.0}
    with pytest.raises(ValidationError, match="Inconsistência temporal"):
        StudentCycleInput.model_validate(bad)


def test_invalid_category_is_rejected() -> None:
    base = get_synthetic_demo_payloads()["valid_watch"]
    bad = {**base, "genero_t": "Nao_Mapeado", "tipo_instituicao_t": "Escola_Inventada"}
    with pytest.raises(ValidationError) as exc_info:
        StudentCycleInput.model_validate(bad)
    error_fields = {".".join(str(x) for x in e["loc"]) for e in exc_info.value.errors()}
    assert "genero_t" in error_fields
    assert "tipo_instituicao_t" in error_fields


def test_separate_pii_extra_field_and_impossible_tenure_demo_payloads() -> None:
    payloads = get_synthetic_demo_payloads()
    with pytest.raises(ValidationError) as pii_exc:
        StudentCycleInput.model_validate(payloads["invalid_pii_extra_field"])
    pii_fields = {".".join(str(x) for x in e["loc"]) for e in pii_exc.value.errors()}
    assert "nome" in pii_fields
    assert "ra" in pii_fields

    with pytest.raises(ValidationError, match="Inconsistência temporal"):
        StudentCycleInput.model_validate(payloads["invalid_impossible_tenure"])


def test_all_optional_fields_none_pass_validation() -> None:
    base = get_synthetic_demo_payloads()["valid_watch"]
    minimal = {
        **base,
        "ipp_t": None,
        "mat_t": None,
        "por_t": None,
        "ing_t": None,
        "num_av_t": None,
    }
    parsed = StudentCycleInput.model_validate(minimal)
    assert parsed.ipp_t is None
    assert parsed.mat_t is None
    assert parsed.por_t is None
    assert parsed.ing_t is None
    assert parsed.num_av_t is None
