"""Unit tests for Pydantic request and response schemas."""

import pytest
from pydantic import ValidationError

from app.schemas.evidence import (
    DimensionResult,
    DimensionStatus,
    EvidenceExtractRequest,
    EvidenceExtractResponse,
    EvidenceItem,
    ExtractionMetadata,
    STARDimensions,
    ValidationSummary,
)


def test_request_accepts_valid_payload() -> None:
    """Valid request payload should parse cleanly with defaults."""
    req = EvidenceExtractRequest(
        request_id="req-001",
        question_id="q-001",
        question="Ceritakan pengalaman ketika Anda menyelesaikan konflik dalam tim.",
        language="id",
        transcript="Pada proyek kuliah, saya mengatur ulang pembagian tugas tim.",
    )
    assert req.request_id == "req-001"
    assert req.language == "id"
    assert req.options.include_summary is True


def test_request_rejects_empty_transcript() -> None:
    """Empty or whitespace-only transcript must be rejected."""
    with pytest.raises(ValidationError):
        EvidenceExtractRequest(
            question="Ceritakan pengalaman kerja tim Anda.",
            transcript="",
        )

    with pytest.raises(ValidationError):
        EvidenceExtractRequest(
            question="Ceritakan pengalaman kerja tim Anda.",
            transcript="   \n\t  ",
        )


def test_request_rejects_empty_question() -> None:
    """Empty or whitespace-only question must be rejected."""
    with pytest.raises(ValidationError):
        EvidenceExtractRequest(
            question="   ",
            transcript="Saya membantu tim menyelesaikan proyek tepat waktu.",
        )


def test_response_schema_validates_contract() -> None:
    """Target response contract should serialize with all STAR dimensions."""
    empty_dim = DimensionResult(
        status=DimensionStatus.INSUFFICIENT_EVIDENCE,
        evidence=[],
        missing_information=["Belum disebutkan."],
    )
    resp = EvidenceExtractResponse(
        request_id="req-001",
        status="completed",
        summary="Ringkasan singkat.",
        dimensions=STARDimensions(
            situation=DimensionResult(
                status=DimensionStatus.SUPPORTED,
                evidence=[
                    EvidenceItem(
                        text="Tim mengalami konflik pembagian tugas.",
                        quote="tim mengalami konflik pembagian tugas",
                        verified=True,
                    )
                ],
                missing_information=[],
            ),
            task=empty_dim,
            action=empty_dim,
            result=empty_dim,
        ),
        validation=ValidationSummary(all_quotes_verified=True, warnings=[]),
        metadata=ExtractionMetadata(
            model="mock/mock-star-extractor",
            prompt_version="star_extraction_v1",
            extractor_version="0.1.0",
        ),
    )
    dumped = resp.model_dump()
    assert dumped["dimensions"]["situation"]["status"] == "SUPPORTED"
    assert dumped["dimensions"]["result"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert "score" not in dumped
