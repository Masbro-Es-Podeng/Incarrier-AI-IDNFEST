"""Unit tests for deterministic quote validation."""

from app.schemas.evidence import RawEvidenceItem
from app.services.quote_validator import (
    normalize_for_match,
    validate_evidence_items,
    verify_quote,
)


def test_exact_quote_match_returns_verified_and_offsets() -> None:
    """Exact substring quote passes verification with exact character span."""
    transcript = "Pada proyek kuliah, tim saya mengalami konflik pembagian tugas."
    quote = "tim saya mengalami konflik pembagian tugas"
    result = verify_quote(transcript, quote)

    assert result.verified is True
    assert result.source_start is not None
    assert result.source_end is not None
    assert transcript[result.source_start : result.source_end] == quote


def test_quote_matches_despite_whitespace_and_case_differences() -> None:
    """Quote validator handles whitespace and capitalization differences cleanly."""
    transcript = "Pada proyek kuliah,   tim\t saya\nmengalami Konflik pembagian tugas."
    quote = "Tim Saya Mengalami konflik Pembagian Tugas"
    result = verify_quote(transcript, quote)

    assert result.verified is True
    assert result.source_start is not None
    assert result.source_end is not None
    assert (
        normalize_for_match(transcript[result.source_start : result.source_end])
        == normalize_for_match(quote)
    )
    # Original transcript must remain untouched.
    assert "   tim\t saya\nmengalami" in transcript


def test_fabricated_quote_fails_validation() -> None:
    """Quotes not present in the transcript must fail verification."""
    transcript = "Saya mengatur ulang jadwal rapat mingguan tim."
    result = verify_quote(transcript, "Produktivitas tim meningkat 40 persen.")

    assert result.verified is False
    assert result.source_start is None
    assert result.source_end is None


def test_empty_quote_fails_validation() -> None:
    """Blank quotes must fail verification."""
    assert verify_quote("Saya bekerja di tim.", "   ").verified is False


def test_validate_evidence_items_marks_invalid_with_warning() -> None:
    """Invalid quotes remain unverified and produce a warning without changing quote text."""
    transcript = "Saya membagi tugas menjadi tiga bagian."
    items = [
        RawEvidenceItem(text="Membagi tugas.", quote="Saya membagi tugas"),
        RawEvidenceItem(text="Meningkatkan omzet.", quote="Omzet naik dua kali lipat"),
    ]
    validated, warnings = validate_evidence_items(transcript, "action", items)

    assert validated[0].verified is True
    assert validated[1].verified is False
    assert validated[1].quote == "Omzet naik dua kali lipat"
    assert len(warnings) == 1
    assert "action" in warnings[0]
