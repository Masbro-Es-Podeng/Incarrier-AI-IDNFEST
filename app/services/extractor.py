"""Core STAR evidence extraction service."""

import json
import re

from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import LLMClient, LLMMalformedOutputError
from app.schemas.evidence import (
    DimensionResult,
    EvidenceExtractRequest,
    EvidenceExtractResponse,
    ExtractionMetadata,
    RawSTARExtraction,
    STARDimensions,
    ValidationSummary,
)
from app.services.prompt_builder import build_star_prompt
from app.services.quote_validator import validate_evidence_items
from app.services.status_classifier import classify_dimension

logger = setup_logging()

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


def parse_raw_extraction(raw_text: str) -> RawSTARExtraction:
    """Parse raw LLM output text into a validated RawSTARExtraction model."""
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMMalformedOutputError("LLM output is not valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise LLMMalformedOutputError("LLM output JSON root must be an object.")

    try:
        return RawSTARExtraction.model_validate(parsed)
    except ValidationError as exc:
        raise LLMMalformedOutputError(
            "LLM output JSON does not match expected STAR extraction schema."
        ) from exc


class STARExtractorService:
    """Coordinates prompt building, LLM extraction, quote validation, and classification."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings

    async def extract(
        self, request: EvidenceExtractRequest
    ) -> EvidenceExtractResponse:
        """Run STAR evidence extraction and deterministic validation on a transcript."""
        prompt = build_star_prompt(
            question=request.question,
            transcript=request.transcript,
            language=request.language,
            prompt_version=self._settings.prompt_version,
        )

        logger.info(
            "Starting STAR extraction request_id=%s model=%s prompt=%s",
            request.request_id,
            self._llm_client.model_name,
            self._settings.prompt_version,
        )

        raw_output = await self._llm_client.extract_star_evidence(prompt)
        raw_extraction = parse_raw_extraction(raw_output)

        dimensions, warnings, total_proposed, total_verified = (
            self._validate_and_classify(request.transcript, raw_extraction)
        )

        overall_status = (
            "failed" if total_proposed > 0 and total_verified == 0 else "completed"
        )
        summary = (
            raw_extraction.summary
            if request.options.include_summary and raw_extraction.summary
            else None
        )

        return EvidenceExtractResponse(
            request_id=request.request_id,
            status=overall_status,
            summary=summary,
            dimensions=dimensions,
            validation=ValidationSummary(
                all_quotes_verified=(len(warnings) == 0),
                warnings=warnings,
            ),
            metadata=ExtractionMetadata(
                model=self._llm_client.model_name,
                prompt_version=self._settings.prompt_version,
                extractor_version=self._settings.extractor_version,
            ),
        )

    @staticmethod
    def _validate_and_classify(
        original_transcript: str,
        raw: RawSTARExtraction,
    ) -> tuple[STARDimensions, list[str], int, int]:
        """Validate candidate quotes against original transcript and classify each dimension."""
        all_warnings: list[str] = []
        total_proposed = 0
        total_verified = 0
        results: dict[str, DimensionResult] = {}

        for dim_name in ("situation", "task", "action", "result"):
            raw_dim = getattr(raw.dimensions, dim_name)
            validated_items, dim_warnings = validate_evidence_items(
                transcript=original_transcript,
                dimension_name=dim_name,
                raw_items=raw_dim.evidence,
            )
            all_warnings.extend(dim_warnings)
            total_proposed += len(validated_items)
            total_verified += sum(1 for item in validated_items if item.verified)

            results[dim_name] = classify_dimension(
                dimension_name=dim_name,
                validated_items=validated_items,
                missing_information=raw_dim.missing_information,
                is_partial=raw_dim.is_partial,
            )

        return (
            STARDimensions(**results),
            all_warnings,
            total_proposed,
            total_verified,
        )
