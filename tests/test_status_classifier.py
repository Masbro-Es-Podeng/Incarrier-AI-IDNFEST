"""Unit tests for deterministic STAR dimension status classification."""

from app.schemas.evidence import DimensionStatus, EvidenceItem
from app.services.status_classifier import classify_dimension


def test_empty_evidence_yields_insufficient_evidence() -> None:
    """Dimension without evidence must be classified as INSUFFICIENT_EVIDENCE."""
    result = classify_dimension(
        dimension_name="result",
        validated_items=[],
        missing_information=[],
    )
    assert result.status == DimensionStatus.INSUFFICIENT_EVIDENCE
    assert result.evidence == []
    assert len(result.missing_information) == 1


def test_unverified_evidence_does_not_count_as_supported() -> None:
    """Dimension where all quotes failed verification must be INVALID."""
    invalid_only = [
        EvidenceItem(
            text="Proyek selesai lebih cepat.",
            quote="Proyek selesai tiga hari lebih cepat",
            verified=False,
        )
    ]
    result = classify_dimension(
        dimension_name="result",
        validated_items=invalid_only,
        missing_information=[],
    )
    assert result.status == DimensionStatus.INVALID
    assert result.evidence[0].verified is False


def test_verified_evidence_yields_supported() -> None:
    """Dimension with verified specific evidence is classified as SUPPORTED."""
    valid_items = [
        EvidenceItem(
            text="Kandidat membuat jadwal harian.",
            quote="Saya membuat jadwal rapat harian dan daftar tugas.",
            source_start=0,
            source_end=48,
            verified=True,
        )
    ]
    result = classify_dimension(
        dimension_name="action",
        validated_items=valid_items,
        missing_information=[],
    )
    assert result.status == DimensionStatus.SUPPORTED


def test_team_only_action_is_classified_as_partial() -> None:
    """Action dimension using only team pronouns ('kami'/'kita') is PARTIAL."""
    team_items = [
        EvidenceItem(
            text="Tim memperbaiki modul backend.",
            quote="Kami memperbaiki modul backend bersama-sama.",
            source_start=0,
            source_end=42,
            verified=True,
        )
    ]
    result = classify_dimension(
        dimension_name="action",
        validated_items=team_items,
        missing_information=[],
    )
    assert result.status == DimensionStatus.PARTIAL
    assert any("kontribusi personal" in msg.casefold() for msg in result.missing_information)


def test_team_only_task_is_classified_as_partial() -> None:
    """Task dimension using only team pronouns ('kami'/'kita') is PARTIAL."""
    team_task_items = [
        EvidenceItem(
            text="Tim diminta mengoptimalkan API.",
            quote="Kami diminta mengoptimalkan performa API.",
            source_start=0,
            source_end=41,
            verified=True,
        )
    ]
    result = classify_dimension(
        dimension_name="task",
        validated_items=team_task_items,
        missing_information=[],
    )
    assert result.status == DimensionStatus.PARTIAL
    assert any("kontribusi personal" in msg.casefold() for msg in result.missing_information)


def test_explicit_partial_flag_is_preserved_when_verified() -> None:
    """Verified evidence flagged as partial produces PARTIAL status."""
    items = [
        EvidenceItem(
            text="Ada gambaran umum konteks.",
            quote="Waktu itu proyek sedang padat.",
            source_start=0,
            source_end=30,
            verified=True,
        )
    ]
    result = classify_dimension(
        dimension_name="situation",
        validated_items=items,
        missing_information=["Konteks masalah belum spesifik."],
        is_partial=True,
    )
    assert result.status == DimensionStatus.PARTIAL
