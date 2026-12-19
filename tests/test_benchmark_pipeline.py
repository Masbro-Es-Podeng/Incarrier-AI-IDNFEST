"""Tests for the 24-sample Gate G3 benchmark dataset and runner."""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.llm.mock_client import MockLLMClient
from app.schemas.rubric import RubricDimensionName
from app.services.content_loader import find_question
from app.services.quote_validator import verify_quote
from scripts.benchmark_pipeline import run_benchmark

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


def test_benchmark_dataset_and_annotations_integrity() -> None:
    """All 24 benchmark samples, reference quotes, question IDs, and 0-4 scores must be valid."""
    samples = json.loads(
        (DATASET_DIR / "benchmark_answers.json").read_text(encoding="utf-8")
    )["samples"]
    ann_payload = json.loads(
        (DATASET_DIR / "benchmark_annotations.json").read_text(encoding="utf-8")
    )
    annotations = ann_payload["annotations"]

    assert len(samples) == 24
    assert ann_payload["second_reviewer_checked"] is False

    samples_by_id = {item["id"]: item for item in samples}
    assert set(samples_by_id.keys()) == {item["sample_id"] for item in annotations}

    for sample in samples:
        assert find_question(sample["question_id"]) is not None

    for ann in annotations:
        transcript = samples_by_id[ann["sample_id"]]["transcript"]
        for dim_name in ("situation", "task", "action", "result"):
            for ref_quote in ann["expected_dimensions"][dim_name]["reference_quotes"]:
                assert verify_quote(transcript, ref_quote).verified is True
        for rub_dim in RubricDimensionName:
            score = ann["reference_scores"][rub_dim.value]
            assert isinstance(score, int) and 0 <= score <= 4


@pytest.mark.asyncio
async def test_benchmark_pipeline_runs_with_mock_client() -> None:
    """Benchmark runner computes all Gate G3 extraction, scoring, feedback, and latency metrics."""
    report = await run_benchmark(
        llm_client=MockLLMClient(),
        settings=Settings(llm_provider="mock"),
    )

    assert report["total_samples"] == 24
    assert report["extraction_metrics"]["quote_validity_rate"] == 1.0
    assert 0.0 <= report["scoring_metrics"]["overall_status_accuracy"] <= 1.0
    assert report["scoring_metrics"]["mae_0_to_4"] >= 0.0
    assert report["feedback_metrics"]["llm_validated_count"] > 0
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"]
