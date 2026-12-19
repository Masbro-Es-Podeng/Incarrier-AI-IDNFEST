"""Deterministic status classification for validated STAR dimensions."""

import re

from app.schemas.evidence import DimensionResult, DimensionStatus, EvidenceItem

_TEAM_PRONOUN_RE = re.compile(r"\b(?:kami|kita)\b", flags=re.IGNORECASE)
_SELF_PRONOUN_RE = re.compile(r"\b(?:saya|aku)\b", flags=re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")


def has_self_pronoun(text: str) -> bool:
    """Return True if text contains explicit first-person singular pronouns."""
    return bool(_SELF_PRONOUN_RE.search(text))


def has_numeric_detail(text: str) -> bool:
    """Return True if text contains digits indicating concrete figures."""
    return bool(_HAS_DIGIT_RE.search(text))


def is_team_only_contribution(items: list[EvidenceItem]) -> bool:
    """Return True if all verified quotes use team pronouns without personal pronouns."""
    if not items:
        return False
    return all(
        bool(_TEAM_PRONOUN_RE.search(item.quote)) and not has_self_pronoun(item.quote)
        for item in items
    )


def _are_quotes_too_brief(items: list[EvidenceItem]) -> bool:
    """Return True if every verified quote is fewer than 3 words without numeric specifics."""
    if not items:
        return False
    return all(
        len(item.quote.split()) < 3 and not has_numeric_detail(item.quote)
        for item in items
    )


def classify_dimension(
    dimension_name: str,
    validated_items: list[EvidenceItem],
    missing_information: list[str],
    is_partial: bool = False,
) -> DimensionResult:
    """Classify sufficiency status for a single STAR dimension deterministically.

    Unverified items (verified=False) never count toward SUPPORTED or PARTIAL.
    """
    notes = list(missing_information)
    verified_items = [item for item in validated_items if item.verified]

    if not validated_items:
        if not notes:
            notes.append(
                f"Bukti eksplisit untuk dimensi {dimension_name} belum tersedia pada transkrip."
            )
        return DimensionResult(
            status=DimensionStatus.INSUFFICIENT_EVIDENCE,
            evidence=[],
            missing_information=notes,
        )

    if not verified_items:
        notes.append(
            f"Kutipan kandidat untuk dimensi {dimension_name} gagal diverifikasi terhadap transkrip."
        )
        return DimensionResult(
            status=DimensionStatus.INVALID,
            evidence=validated_items,
            missing_information=notes,
        )

    if dimension_name in {"task", "action"} and is_team_only_contribution(
        verified_items
    ):
        clarification = (
            "Kontribusi personal kandidat masih bercampur dengan tindakan tim ('kami'/'kita')."
        )
        if clarification not in notes:
            notes.append(clarification)
        return DimensionResult(
            status=DimensionStatus.PARTIAL,
            evidence=validated_items,
            missing_information=notes,
        )

    if is_partial or _are_quotes_too_brief(verified_items):
        if not notes:
            notes.append(
                f"Petunjuk untuk dimensi {dimension_name} ditemukan, tetapi detail spesifik masih kurang."
            )
        return DimensionResult(
            status=DimensionStatus.PARTIAL,
            evidence=validated_items,
            missing_information=notes,
        )

    return DimensionResult(
        status=DimensionStatus.SUPPORTED,
        evidence=validated_items,
        missing_information=notes,
    )
