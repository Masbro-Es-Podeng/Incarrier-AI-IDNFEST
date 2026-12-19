"""Grounded Rina feedback writer with output validation and deterministic fallback."""

import json
import re

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import LLMClient, LLMError
from app.schemas.evidence import DimensionStatus, EvidenceExtractResponse
from app.schemas.feedback import FeedbackResult, RawFeedbackOutput
from app.schemas.rubric import RubricDimensionName
from app.schemas.scoring import OverallEvaluationStatus, ScoringResult
from app.services.json_parser import parse_json_model
from app.services.prompt_builder import build_feedback_prompt
from app.services.quote_validator import normalize_for_match

logger = setup_logging()

_DOUBLE_QUOTED_RE = re.compile(r'"([^"\n]{15,})"')
_FORBIDDEN_CLAIM_RE = re.compile(
    r"\b(?:dijamin\s+lolos|pasti\s+diterima|merupakan\s+penilaian\s+hr\s+resmi|skor\s+100)\b",
    flags=re.IGNORECASE,
)
_FAKE_NUMERIC_SCORE_RE = re.compile(
    r"\bskor\s*(?:akhir|total)?\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:/\s*(?:4|100)|persen|%)\b",
    flags=re.IGNORECASE,
)

_RINA_SYSTEM_PROMPT = (
    "You are Rina, a warm and neutral AI interview practice coach. "
    "Never invent facts, quotes, or scores. Output valid JSON only."
)


def _collect_verified_quotes(extraction: EvidenceExtractResponse) -> list[str]:
    """Return deduplicated verified quotes in STAR order."""
    seen: set[str] = set()
    quotes: list[str] = []
    for dim_name in ("situation", "task", "action", "result"):
        dim = getattr(extraction.dimensions, dim_name)
        for item in dim.evidence:
            if item.verified and item.quote not in seen:
                seen.add(item.quote)
                quotes.append(item.quote)
    return quotes


def _collect_missing_information(extraction: EvidenceExtractResponse) -> list[str]:
    """Return missing_information items from non-SUPPORTED STAR dimensions."""
    notes: list[str] = []
    for dim_name in ("situation", "task", "action", "result"):
        dim = getattr(extraction.dimensions, dim_name)
        if dim.status != DimensionStatus.SUPPORTED:
            for msg in dim.missing_information:
                if msg not in notes:
                    notes.append(f"[{dim_name}] {msg}")
    return notes


def _build_limitations(scoring: ScoringResult) -> list[str]:
    """Build transparent limitations list per PRD 6.9 & AC-09."""
    limitations = [
        "Simulasi latihan berbasis AI untuk persiapan interview, bukan penilaian HR resmi atau prediksi hasil rekrutmen."
    ]
    limitations.extend(scoring.insufficient_reasons)
    return limitations


def build_deterministic_fallback_feedback(
    extraction: EvidenceExtractResponse,
    scoring: ScoringResult,
    feedback_prompt_version: str,
    warnings: list[str] | None = None,
) -> FeedbackResult:
    """Generate safe, grounded feedback without an LLM when fallback is needed."""
    verified_quotes = _collect_verified_quotes(extraction)
    strengths: list[str] = []
    if verified_quotes:
        strengths.append(
            f'Jawaban Anda sudah memuat bukti konkret seperti "{verified_quotes[0]}".'
        )

    improvement_actions: list[str] = []
    if scoring.overall_status == OverallEvaluationStatus.INVALID:
        summary = (
            "Belum ada kutipan bukti yang berhasil diverifikasi terhadap transkrip, "
            "sehingga jawaban belum dapat diberi skor."
        )
        improvement_actions.append(
            "Periksa kembali transkrip jawaban Anda dan pastikan cerita pengalaman disampaikan secara jelas."
        )
    elif scoring.overall_status == OverallEvaluationStatus.INSUFFICIENT_EVIDENCE:
        summary = (
            "Bukti pengalaman pada jawaban ini belum cukup untuk dinilai dengan rubrik STAR."
        )
        if scoring.suggested_probe is not None:
            improvement_actions.append(
                f"Tambahkan konteks pada bagian {scoring.suggested_probe.dimension.value}: "
                f"{scoring.suggested_probe.prompt}"
            )
        else:
            improvement_actions.append(
                "Ceritakan satu pengalaman nyata dari kuliah, proyek, organisasi, atau magang dengan peran dan tindakan Anda sendiri."
            )
    else:
        summary = (
            f"Jawaban Anda berhasil dinilai dengan status {scoring.overall_status.value} "
            f"({scoring.overall_score}/4.0 berdasarkan rubrik {scoring.rubric_version})."
        )
        weak_dims = sorted(
            (
                dim_score
                for dim_score in scoring.dimensions.values()
                if dim_score.dimension
                in {
                    RubricDimensionName.SITUATION,
                    RubricDimensionName.TASK,
                    RubricDimensionName.ACTION,
                    RubricDimensionName.RESULT,
                }
                and dim_score.score < 3
            ),
            key=lambda item: (item.score, -item.weight),
        )
        for weak in weak_dims[:2]:
            improvement_actions.append(
                f"Perkuat bagian {weak.dimension.value}: {weak.rationale}"
            )
        if not improvement_actions:
            improvement_actions.append(
                "Pertahankan struktur STAR yang sudah runtut dan pertajam metrik dampak bila tersedia."
            )

    if scoring.suggested_probe is not None and len(improvement_actions) < 2:
        probe_tip = (
            f"Untuk melengkapi {scoring.suggested_probe.dimension.value}, "
            f"coba jawab: {scoring.suggested_probe.prompt}"
        )
        if probe_tip not in improvement_actions:
            improvement_actions.append(probe_tip)

    return FeedbackResult(
        summary=summary,
        strengths=strengths,
        improvement_actions=improvement_actions[:2],
        closing_note=(
            "Saya Rina, asisten latihan AI Anda—hasil ini untuk membantu latihan bertahap, "
            "bukan penentu hasil rekrutmen."
        ),
        cited_quotes=verified_quotes[:2],
        limitations=_build_limitations(scoring),
        source="deterministic_fallback",
        feedback_prompt_version=feedback_prompt_version,
        validation_warnings=list(warnings or []),
    )


def validate_feedback_output(
    raw_feedback: RawFeedbackOutput,
    scoring: ScoringResult,
    verified_quotes: list[str],
) -> list[str]:
    """Validate LLM feedback against grounding, non-score-alteration, and safety rules.

    Returns a list of violation messages; empty list means valid.
    """
    violations: list[str] = []
    combined_text = " ".join(
        [
            raw_feedback.summary,
            *raw_feedback.strengths,
            *raw_feedback.improvement_actions,
            raw_feedback.closing_note,
        ]
    )

    if _FORBIDDEN_CLAIM_RE.search(combined_text):
        violations.append("Feedback contained forbidden guarantee or non-simulation claim.")

    if (
        scoring.overall_status != OverallEvaluationStatus.SCORED
        and _FAKE_NUMERIC_SCORE_RE.search(combined_text)
    ):
        violations.append(
            "Feedback stated a numeric overall score when overall_status is not SCORED."
        )

    normalized_verified = [normalize_for_match(q) for q in verified_quotes]
    strengths_text = " ".join(raw_feedback.strengths)
    for quoted_segment in _DOUBLE_QUOTED_RE.findall(strengths_text):
        norm_seg = normalize_for_match(quoted_segment)
        if not any(norm_seg in vq or vq in norm_seg for vq in normalized_verified):
            violations.append(
                "Feedback cited a double-quoted snippet not present in verified quotes."
            )
            break

    return violations


class FeedbackWriterService:
    """Generates grounded, validated feedback with automatic deterministic fallback."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings

    async def write_feedback(
        self,
        question: str,
        extraction: EvidenceExtractResponse,
        scoring: ScoringResult,
        request_id: str | None = None,
    ) -> FeedbackResult:
        """Generate feedback via LLM, validate it, or fall back deterministically."""
        verified_quotes = _collect_verified_quotes(extraction)
        missing_info = _collect_missing_information(extraction)

        if scoring.overall_status == OverallEvaluationStatus.INVALID:
            return build_deterministic_fallback_feedback(
                extraction=extraction,
                scoring=scoring,
                feedback_prompt_version=self._settings.feedback_prompt_version,
                warnings=[
                    "Skipped LLM feedback writer because extraction failed quote verification."
                ],
            )

        scoring_summary = json.dumps(
            {
                "overall_status": scoring.overall_status.value,
                "overall_score": scoring.overall_score,
                "overall_percentage": scoring.overall_percentage,
                "rubric_version": scoring.rubric_version,
                "dimensions": {
                    dim.value: {
                        "score": detail.score,
                        "label": detail.level_label,
                        "rationale": detail.rationale,
                    }
                    for dim, detail in scoring.dimensions.items()
                },
            },
            ensure_ascii=False,
        )
        quotes_block = (
            "\n".join(f"- {q}" for q in verified_quotes)
            if verified_quotes
            else "(tidak ada)"
        )
        missing_block = (
            "\n".join(f"- {m}" for m in missing_info)
            if missing_info
            else "(tidak ada)"
        )
        probe_block = (
            scoring.suggested_probe.prompt
            if scoring.suggested_probe is not None
            else "(tidak ada)"
        )

        prompt = build_feedback_prompt(
            question=question,
            scoring_summary=scoring_summary,
            verified_quotes=quotes_block,
            missing_information=missing_block,
            suggested_probe=probe_block,
            prompt_version=self._settings.feedback_prompt_version,
        )

        try:
            raw_text = await self._llm_client.generate_json(
                prompt=prompt,
                system_prompt=_RINA_SYSTEM_PROMPT,
            )
            parsed = parse_json_model(raw_text, RawFeedbackOutput)
        except LLMError as exc:
            logger.warning(
                "Feedback LLM error (%s), using deterministic fallback request_id=%s",
                type(exc).__name__,
                request_id,
            )
            return build_deterministic_fallback_feedback(
                extraction=extraction,
                scoring=scoring,
                feedback_prompt_version=self._settings.feedback_prompt_version,
                warnings=[f"Fallback used due to LLM error ({type(exc).__name__})."],
            )

        violations = validate_feedback_output(
            raw_feedback=parsed,
            scoring=scoring,
            verified_quotes=verified_quotes,
        )
        if violations:
            logger.warning(
                "Feedback output rejected by validator, using deterministic fallback request_id=%s reasons=%s",
                request_id,
                "; ".join(violations),
            )
            return build_deterministic_fallback_feedback(
                extraction=extraction,
                scoring=scoring,
                feedback_prompt_version=self._settings.feedback_prompt_version,
                warnings=violations,
            )

        return FeedbackResult(
            summary=parsed.summary,
            strengths=parsed.strengths,
            improvement_actions=parsed.improvement_actions,
            closing_note=parsed.closing_note,
            cited_quotes=verified_quotes[:2],
            limitations=_build_limitations(scoring),
            source="llm_validated",
            feedback_prompt_version=self._settings.feedback_prompt_version,
            validation_warnings=[],
        )
