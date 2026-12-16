"""Deterministic quote validation against the original interview transcript."""

from dataclasses import dataclass

from app.schemas.evidence import EvidenceItem, RawEvidenceItem


@dataclass(frozen=True)
class QuoteMatchResult:
    """Outcome of verifying a single quote against a source transcript."""

    verified: bool
    source_start: int | None
    source_end: int | None


def normalize_for_match(text: str) -> str:
    """Normalize whitespace and casefold text solely for quote matching."""
    return " ".join(text.split()).casefold()


def _normalize_with_source_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize whitespace and casefold text while tracking original char spans."""
    norm_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    in_space = False
    has_started = False

    for idx, ch in enumerate(text):
        if ch.isspace():
            if has_started and not in_space:
                norm_chars.append(" ")
                spans.append((idx, idx + 1))
                in_space = True
            continue

        has_started = True
        in_space = False
        folded = ch.casefold()
        for folded_ch in folded:
            norm_chars.append(folded_ch)
            spans.append((idx, idx + 1))

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        spans.pop()

    return "".join(norm_chars), spans


def verify_quote(transcript: str, quote: str) -> QuoteMatchResult:
    """Verify that quote exists verbatim in transcript (ignoring case/whitespace).

    Exact character offsets are returned only when matched against the original
    transcript; otherwise source_start and source_end are None.
    """
    if not quote or not quote.strip():
        return QuoteMatchResult(verified=False, source_start=None, source_end=None)

    exact_idx = transcript.find(quote)
    if exact_idx != -1:
        return QuoteMatchResult(
            verified=True,
            source_start=exact_idx,
            source_end=exact_idx + len(quote),
        )

    norm_transcript, spans = _normalize_with_source_spans(transcript)
    norm_quote = normalize_for_match(quote)
    if not norm_quote:
        return QuoteMatchResult(verified=False, source_start=None, source_end=None)

    match_idx = norm_transcript.find(norm_quote)
    if match_idx == -1:
        return QuoteMatchResult(verified=False, source_start=None, source_end=None)

    end_norm_idx = match_idx + len(norm_quote) - 1
    source_start = spans[match_idx][0]
    source_end = spans[end_norm_idx][1]
    return QuoteMatchResult(
        verified=True,
        source_start=source_start,
        source_end=source_end,
    )


def validate_evidence_items(
    transcript: str,
    dimension_name: str,
    raw_items: list[RawEvidenceItem],
) -> tuple[list[EvidenceItem], list[str]]:
    """Validate all candidate evidence items for one STAR dimension.

    Preserves original model quotes with verified=False when verification fails
    so downstream consumers and reviewers never confuse them with valid evidence.
    """
    validated: list[EvidenceItem] = []
    warnings: list[str] = []

    for index, raw_item in enumerate(raw_items, start=1):
        match = verify_quote(transcript, raw_item.quote)
        validated.append(
            EvidenceItem(
                text=raw_item.text,
                quote=raw_item.quote,
                source_start=match.source_start,
                source_end=match.source_end,
                verified=match.verified,
            )
        )
        if not match.verified:
            warnings.append(
                f"Quote #{index} in dimension '{dimension_name}' could not be verified in transcript."
            )

    return validated, warnings
