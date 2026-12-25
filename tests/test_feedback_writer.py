"""Unit tests for Rina feedback writer, validator, and deterministic fallback."""

import json

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.llm.base import LLMTimeoutError
from app.llm.mock_client import MockLLMClient
from app.schemas.evidence import (
    DimensionResult,
    DimensionStatus,
    EvidenceExtractResponse,
    EvidenceItem,
    ExtractionMetadata,
    STARDimensions,
    ValidationSummary,
)
from app.schemas.feedback import RawFeedbackOutput
from app.services.content_loader import load_rubric
from app.services.feedback_writer import FeedbackWriterService
from app.services.scorer import score_star_evidence


def _sample_scored_context():
    rubric = load_rubric("rubric_star_v1")
    question_text = "Ceritakan masalah teknis autentikasi yang pernah Anda selesaikan."
    transcript = (
        "Menjelang rilis proyek organisasi, halaman login gagal diakses pengguna baru. "
        "Saya bertanggung jawab memperbaiki alur autentikasi. Saya memeriksa log server, "
        "menemukan query token kedaluwarsa terlalu cepat, lalu saya memperbaiki TTL dan menulis test."
    )
    extraction = EvidenceExtractResponse(
        request_id="fb-01",
        status="completed",
        summary="Kandidat memperbaiki bug autentikasi sebelum rilis.",
        dimensions=STARDimensions(
            situation=DimensionResult(
                status=DimensionStatus.SUPPORTED,
                evidence=[
                    EvidenceItem(
                        text="Halaman login gagal diakses.",
                        quote="halaman login gagal diakses pengguna baru",
                        source_start=36,
                        source_end=75,
                        verified=True,
                    )
                ],
                missing_information=[],
            ),
            task=DimensionResult(
                status=DimensionStatus.SUPPORTED,
                evidence=[
                    EvidenceItem(
                        text="Tanggung jawab autentikasi.",
                        quote="Saya bertanggung jawab memperbaiki alur autentikasi",
                        source_start=77,
                        source_end=127,
                        verified=True,
                    )
                ],
                missing_information=[],
            ),
            action=DimensionResult(
                status=DimensionStatus.SUPPORTED,
                evidence=[
                    EvidenceItem(
                        text="Perbaikan TTL dan test.",
                        quote="Saya memeriksa log server, menemukan query token kedaluwarsa terlalu cepat, lalu saya memperbaiki TTL dan menulis test",
                        source_start=129,
                        source_end=247,
                        verified=True,
                    )
                ],
                missing_information=[],
            ),
            result=DimensionResult(
                status=DimensionStatus.INSUFFICIENT_EVIDENCE,
                evidence=[],
                missing_information=["Hasil setelah perbaikan belum disebutkan."],
            ),
        ),
        validation=ValidationSummary(all_quotes_verified=True, warnings=[]),
        metadata=ExtractionMetadata(
            model="mock/mock-star-extractor",
            prompt_version="star_extraction_v2",
            extractor_version="0.1.0",
        ),
    )
    scoring = score_star_evidence(
        extraction=extraction,
        question_text=question_text,
        transcript=transcript,
        rubric=rubric,
        question_item=None,
    )
    return question_text, extraction, scoring


@pytest.mark.asyncio
async def test_feedback_writer_returns_validated_llm_feedback() -> None:
    """Grounded LLM feedback passes validation and records cited quotes."""
    question, extraction, scoring = _sample_scored_context()
    service = FeedbackWriterService(llm_client=MockLLMClient(), settings=Settings())

    result = await service.write_feedback(
        question=question,
        extraction=extraction,
        scoring=scoring,
        request_id="fb-01",
    )

    assert result.source == "llm_validated"
    assert 1 <= len(result.improvement_actions) <= 2
    assert len(result.cited_quotes) >= 1
    assert result.feedback_prompt_version == "feedback_writer_v1"
    assert any("simulasi" in note.casefold() for note in result.limitations)


@pytest.mark.asyncio
async def test_feedback_writer_allows_non_hr_disclaimer_and_probe_quotes() -> None:
    """Standard 'bukan penilaian HR resmi' disclaimer must not trigger false rejection."""
    question, extraction, scoring = _sample_scored_context()
    valid_payload = json.dumps(
        {
            "summary": "Ini adalah simulasi latihan AI, bukan penilaian HR resmi.",
            "strengths": [
                'Kandidat menjelaskan kendala secara konkret: "halaman login gagal diakses pengguna baru".'
            ],
            "improvement_actions": [
                'Tambahkan hasil akhir dengan menjawab: "Setelah perbaikan diterapkan, bagaimana hasilnya?"'
            ],
            "closing_note": "Simulasi latihan ini bukan penilaian HR resmi.",
        }
    )
    writer = FeedbackWriterService(
        llm_client=MockLLMClient(feedback_response_text=valid_payload),
        settings=Settings(),
    )
    result = await writer.write_feedback(
        question=question,
        extraction=extraction,
        scoring=scoring,
    )
    assert result.source == "llm_validated"
    assert result.validation_warnings == []


@pytest.mark.asyncio
async def test_feedback_writer_falls_back_on_timeout_and_malformed_json() -> None:
    """LLM timeout or malformed JSON falls back safely to deterministic template."""
    question, extraction, scoring = _sample_scored_context()

    timeout_writer = FeedbackWriterService(
        llm_client=MockLLMClient(error=LLMTimeoutError("timed out")),
        settings=Settings(),
    )
    timeout_fb = await timeout_writer.write_feedback(
        question=question,
        extraction=extraction,
        scoring=scoring,
        request_id="fb-timeout",
    )
    assert timeout_fb.source == "deterministic_fallback"
    assert 1 <= len(timeout_fb.improvement_actions) <= 2
    assert len(timeout_fb.validation_warnings) == 1

    bad_json_writer = FeedbackWriterService(
        llm_client=MockLLMClient(feedback_response_text="{bad json"),
        settings=Settings(),
    )
    bad_fb = await bad_json_writer.write_feedback(
        question=question,
        extraction=extraction,
        scoring=scoring,
        request_id="fb-bad",
    )
    assert bad_fb.source == "deterministic_fallback"


@pytest.mark.asyncio
async def test_feedback_writer_rejects_fabricated_quote_citation() -> None:
    """LLM citing a quote not in verified_quotes triggers deterministic fallback."""
    question, extraction, scoring = _sample_scored_context()
    fabricated_payload = json.dumps(
        {
            "summary": "Jawaban cukup baik.",
            "strengths": ['Kandidat berhasil "meningkatkan omzet perusahaan hingga 500 persen dalam seminggu".'],
            "improvement_actions": ["Tambahkan hasil pengujian setelah perbaikan TTL."],
            "closing_note": "Terus berlatih dengan Rina.",
        }
    )
    writer = FeedbackWriterService(
        llm_client=MockLLMClient(feedback_response_text=fabricated_payload),
        settings=Settings(),
    )

    result = await writer.write_feedback(
        question=question,
        extraction=extraction,
        scoring=scoring,
    )

    assert result.source == "deterministic_fallback"
    assert any("not present in verified quotes" in w for w in result.validation_warnings)


@pytest.mark.asyncio
async def test_feedback_writer_rejects_fake_score_when_insufficient_evidence() -> None:
    """Feedback stating a numeric score when overall_status is INSUFFICIENT_EVIDENCE is rejected."""
    rubric = load_rubric("rubric_star_v1")
    question_text = "Ceritakan pengalaman Anda menghadapi perbedaan pendapat di tim."
    empty_dim = DimensionResult(
        status=DimensionStatus.INSUFFICIENT_EVIDENCE,
        evidence=[],
        missing_information=["Belum ada bukti."],
    )
    extraction = EvidenceExtractResponse(
        request_id="fb-insuff",
        status="completed",
        summary=None,
        dimensions=STARDimensions(
            situation=empty_dim,
            task=empty_dim,
            action=empty_dim,
            result=empty_dim,
        ),
        validation=ValidationSummary(all_quotes_verified=True, warnings=[]),
        metadata=ExtractionMetadata(
            model="mock/mock-star-extractor",
            prompt_version="star_extraction_v2",
            extractor_version="0.1.0",
        ),
    )
    scoring = score_star_evidence(
        extraction=extraction,
        question_text=question_text,
        transcript="Saya suka belajar hal baru.",
        rubric=rubric,
        question_item=None,
    )

    fake_score_payload = json.dumps(
        {
            "summary": "Skor akhir: 85% dan Anda dijamin lolos tahap berikutnya.",
            "strengths": [],
            "improvement_actions": ["Ceritakan satu contoh pengalaman nyata."],
            "closing_note": "Semangat latihan.",
        }
    )
    writer = FeedbackWriterService(
        llm_client=MockLLMClient(feedback_response_text=fake_score_payload),
        settings=Settings(),
    )
    result = await writer.write_feedback(
        question=question_text,
        extraction=extraction,
        scoring=scoring,
    )

    assert result.source == "deterministic_fallback"
    assert len(result.validation_warnings) >= 1


def test_raw_feedback_schema_enforces_one_to_two_improvement_actions() -> None:
    """RawFeedbackOutput rejects 0 or >2 improvement_actions per PRD 6.9."""
    with pytest.raises(ValidationError):
        RawFeedbackOutput(
            summary="Ringkasan.",
            strengths=[],
            improvement_actions=[],
            closing_note="Penutup.",
        )

    with pytest.raises(ValidationError):
        RawFeedbackOutput(
            summary="Ringkasan.",
            strengths=[],
            improvement_actions=["Satu", "Dua", "Tiga"],
            closing_note="Penutup.",
        )
