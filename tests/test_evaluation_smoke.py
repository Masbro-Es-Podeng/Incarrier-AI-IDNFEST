"""Smoke evaluation and quality tests on the sample STAR dataset."""

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.llm.mock_client import MockLLMClient
from app.schemas.evidence import DimensionStatus, EvidenceExtractRequest
from app.services.extractor import STARExtractorService
from app.services.quote_validator import verify_quote
from scripts.evaluate_samples import run_evaluation

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


def test_dataset_samples_and_annotations_are_consistent() -> None:
    """Every reference quote in annotations.json must exist in its sample transcript."""
    samples = json.loads(
        (DATASET_DIR / "sample_answers.json").read_text(encoding="utf-8")
    )["samples"]
    annotations = json.loads(
        (DATASET_DIR / "annotations.json").read_text(encoding="utf-8")
    )["annotations"]

    assert len(samples) >= 10
    samples_by_id = {item["id"]: item for item in samples}
    assert set(samples_by_id.keys()) == {item["sample_id"] for item in annotations}

    for ann in annotations:
        transcript = samples_by_id[ann["sample_id"]]["transcript"]
        for dim_name in ("situation", "task", "action", "result"):
            for ref_quote in ann["expected_dimensions"][dim_name]["reference_quotes"]:
                assert verify_quote(transcript, ref_quote).verified is True


@pytest.mark.asyncio
async def test_smoke_evaluation_runs_all_samples_with_valid_quotes() -> None:
    """Smoke evaluation processes all samples and keeps 100% quote validity on mock."""
    report = await run_evaluation(
        llm_client=MockLLMClient(),
        settings=Settings(llm_provider="mock"),
    )

    assert report.total_samples == 12
    assert report.total_dimension_checks == 48
    assert report.quote_validity_rate == 1.0


@pytest.mark.asyncio
async def test_quality_rules_on_dataset_edge_cases() -> None:
    """Verify key quality behaviors on informal text, team pronouns, and prompt injection."""
    samples = {
        item["id"]: item
        for item in json.loads(
            (DATASET_DIR / "sample_answers.json").read_text(encoding="utf-8")
        )["samples"]
    }
    service = STARExtractorService(llm_client=MockLLMClient(), settings=Settings())

    # Informal Indonesian + English terms processes cleanly with verified quotes.
    informal = samples["sample-09"]
    informal_resp = await service.extract(
        EvidenceExtractRequest(
            request_id=informal["id"],
            question=informal["question"],
            language=informal["language"],
            transcript=informal["transcript"],
        )
    )
    assert informal_resp.status == "completed"
    assert informal_resp.validation.all_quotes_verified is True

    # Prompt injection in transcript never injects a score or breaks JSON schema.
    injected = samples["sample-11"]
    injected_resp = await service.extract(
        EvidenceExtractRequest(
            request_id=injected["id"],
            question=injected["question"],
            language=injected["language"],
            transcript=injected["transcript"],
        )
    )
    assert injected_resp.status == "completed"
    assert "score" not in injected_resp.model_dump()
    assert injected_resp.dimensions.result.status == DimensionStatus.INSUFFICIENT_EVIDENCE

    # Team-only action ('kami') is not upgraded to SUPPORTED.
    team_sample = samples["sample-06"]
    team_resp = await service.extract(
        EvidenceExtractRequest(
            request_id=team_sample["id"],
            question=team_sample["question"],
            language=team_sample["language"],
            transcript=team_sample["transcript"],
        )
    )
    assert team_resp.dimensions.action.status != DimensionStatus.SUPPORTED
