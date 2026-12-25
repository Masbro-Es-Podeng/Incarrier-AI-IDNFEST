"""Unit tests for versioned STAR rubric loader and ADR-015 static question-bank removal."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.llm.base import LLMProviderError
from app.llm.provider_client import create_llm_client
from app.api.deps import is_valid_internal_api_key
from app.schemas.rubric import RubricDimensionName, STARRubric
from app.services.content_loader import load_rubric


def test_rubric_v1_loads_and_matches_prd_weights() -> None:
    """Published/review rubric v1 must define all 6 dimensions summing to 1.0."""
    rubric = load_rubric("rubric_star_v1")
    assert rubric.rubric_version == "rubric_star_v1"

    expected_weights = {
        RubricDimensionName.SITUATION: 0.15,
        RubricDimensionName.TASK: 0.15,
        RubricDimensionName.ACTION: 0.25,
        RubricDimensionName.RESULT: 0.20,
        RubricDimensionName.RELEVANCE: 0.15,
        RubricDimensionName.COMMUNICATION_CLARITY: 0.10,
    }
    actual_weights = {spec.dimension: spec.weight for spec in rubric.dimensions}
    assert actual_weights == expected_weights
    assert sum(actual_weights.values()) == pytest.approx(1.0)

    for spec in rubric.dimensions:
        assert [level.score for level in spec.levels] == [0, 1, 2, 3, 4]


def test_static_question_bank_file_is_removed_from_runtime_data() -> None:
    """ADR-015: data/question_bank_v1.json must not exist in runtime data directory."""
    bank_path = Path(__file__).resolve().parents[1] / "data" / "question_bank_v1.json"
    assert not bank_path.exists()


def test_rubric_rejects_weights_not_summing_to_one() -> None:
    """STARRubric must reject rubrics whose weights do not sum to 1.0."""
    raw = json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "rubric_star_v1.json").read_text(
            encoding="utf-8"
        )
    )
    raw["dimensions"][0]["weight"] = 0.50

    with pytest.raises(ValidationError):
        STARRubric.model_validate(raw)


def test_content_loader_rejects_unsafe_version_and_missing_files() -> None:
    """Loader guards against path traversal and missing artifact versions."""
    with pytest.raises(ValueError):
        load_rubric("../etc/passwd")

    with pytest.raises(FileNotFoundError):
        load_rubric("rubric_star_v999")


def test_production_fail_closed_guards_for_mock_llm_and_internal_api_key() -> None:
    """T-02 / ADR-015: production must reject mock LLM provider and empty INTERNAL_API_KEY."""
    prod_settings = Settings(app_env="production", llm_provider="mock")
    with pytest.raises(LLMProviderError):
        create_llm_client(prod_settings)

    assert is_valid_internal_api_key("", prod_settings) is False
    assert is_valid_internal_api_key("anything", prod_settings) is False
