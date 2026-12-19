"""Unit tests for curated probe selection."""

from app.schemas.evidence import (
    DimensionResult,
    DimensionStatus,
    EvidenceItem,
    STARDimensions,
)
from app.schemas.question_bank import ProbeDimension
from app.services.content_loader import find_question
from app.services.probe_selector import select_curated_probe


def _verified_dim(quote: str, status: DimensionStatus = DimensionStatus.SUPPORTED) -> DimensionResult:
    return DimensionResult(
        status=status,
        evidence=[EvidenceItem(text=quote, quote=quote, source_start=0, source_end=len(quote), verified=True)],
        missing_information=[],
    )


def _empty_dim(msg: str = "Belum ada bukti.") -> DimensionResult:
    return DimensionResult(
        status=DimensionStatus.INSUFFICIENT_EVIDENCE,
        evidence=[],
        missing_information=[msg],
    )


def test_complete_supported_star_returns_no_probe() -> None:
    """When all 4 STAR dimensions are SUPPORTED, no follow-up probe is needed."""
    dims = STARDimensions(
        situation=_verified_dim("Tim mengalami konflik pembagian modul."),
        task=_verified_dim("Tugas saya sebagai ketua kelompok memastikan proyek selesai."),
        action=_verified_dim("Saya membuat rapat pemetaan tugas."),
        result=_verified_dim("Semua fitur selesai dua hari sebelum tenggat."),
    )
    question = find_question("q-conflict-01")
    assert select_curated_probe(dims, question) is None


def test_missing_result_selects_curated_result_probe() -> None:
    """When S, T, A are supported and Result is missing, select curated Result probe."""
    dims = STARDimensions(
        situation=_verified_dim("Halaman login gagal diakses."),
        task=_verified_dim("Saya bertanggung jawab memperbaiki autentikasi."),
        action=_verified_dim("Saya memperbaiki TTL token dan menambah unit test."),
        result=_empty_dim("Hasil perbaikan belum disebutkan."),
    )
    question = find_question("q-problem-01")
    probe = select_curated_probe(dims, question)

    assert probe is not None
    assert probe.dimension == ProbeDimension.RESULT
    assert probe.source == "curated_question_bank"
    assert probe.probe_id == "q-problem-01-r"


def test_zero_verified_dimensions_anchors_with_situation_probe() -> None:
    """When no STAR dimension has verified evidence, anchor with Situation probe first."""
    dims = STARDimensions(
        situation=_empty_dim(),
        task=_empty_dim(),
        action=_empty_dim(),
        result=_empty_dim(),
    )
    question = find_question("q-conflict-02")
    probe = select_curated_probe(dims, question)

    assert probe is not None
    assert probe.dimension == ProbeDimension.SITUATION
    assert probe.probe_id == "q-conflict-02-s"


def test_unregistered_question_uses_curated_fallback_probe() -> None:
    """When question_item is None, probe selector uses deterministic curated fallback."""
    dims = STARDimensions(
        situation=_verified_dim("Aplikasi sering lambat saat jam sibuk."),
        task=_verified_dim("Saya diminta menyelidiki query database."),
        action=_empty_dim("Langkah spesifik belum dijelaskan."),
        result=_empty_dim(),
    )
    probe = select_curated_probe(dims, question_item=None)

    assert probe is not None
    assert probe.dimension == ProbeDimension.ACTION
    assert probe.source == "curated_fallback"
    assert probe.probe_id == "fallback-action-v1"
