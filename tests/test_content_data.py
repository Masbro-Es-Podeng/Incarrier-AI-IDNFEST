"""Unit tests for versioned STAR rubric and curated question bank."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.schemas.question_bank import ProbeDimension, QuestionBank, QuestionType
from app.schemas.rubric import RubricDimensionName, STARRubric
from app.services.content_loader import (
    find_question,
    load_question_bank,
    load_rubric,
)

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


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


def test_question_bank_v1_covers_prd_types_and_sample_dataset() -> None:
    """Question bank v1 covers all PRD question types and all sample dataset question_ids."""
    bank = load_question_bank("question_bank_v1")
    assert len(bank.questions) >= 12

    present_types = {item.question_type for item in bank.questions}
    assert present_types == set(QuestionType)

    samples = json.loads(
        (DATASET_DIR / "sample_answers.json").read_text(encoding="utf-8")
    )["samples"]
    for sample in samples:
        matched = find_question(sample["question_id"], bank_version="question_bank_v1")
        assert matched is not None, f"Missing question_id {sample['question_id']}"
        assert set(matched.probes.keys()) == set(ProbeDimension)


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


def test_question_bank_rejects_duplicate_question_ids() -> None:
    """QuestionBank must reject duplicate question_id values."""
    raw = json.loads(
        (
            Path(__file__).resolve().parents[1] / "data" / "question_bank_v1.json"
        ).read_text(encoding="utf-8")
    )
    raw["questions"].append(raw["questions"][0])

    with pytest.raises(ValidationError):
        QuestionBank.model_validate(raw)


def test_content_loader_rejects_unsafe_version_and_missing_files() -> None:
    """Loader guards against path traversal and missing artifact versions."""
    with pytest.raises(ValueError):
        load_rubric("../etc/passwd")

    with pytest.raises(FileNotFoundError):
        load_question_bank("question_bank_v999")
