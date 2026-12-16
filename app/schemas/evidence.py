"""Request, response, and error contracts for STAR evidence extraction."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DimensionStatus(str, Enum):
    """Deterministic sufficiency status for each STAR dimension."""

    SUPPORTED = "SUPPORTED"
    PARTIAL = "PARTIAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID = "INVALID"


class ExtractOptions(BaseModel):
    """Optional controls for evidence extraction behavior."""

    include_summary: bool = True


class EvidenceExtractRequest(BaseModel):
    """Input payload sent by the main backend to extract STAR evidence."""

    request_id: str | None = Field(default=None, max_length=128)
    question_id: str | None = Field(default=None, max_length=128)
    question: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="id", min_length=2, max_length=16)
    transcript: str = Field(..., min_length=1, max_length=12000)
    options: ExtractOptions = Field(default_factory=ExtractOptions)

    @field_validator("question", "transcript", "language")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        """Reject strings containing only whitespace."""
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace only.")
        return value


class EvidenceItem(BaseModel):
    """Single extracted evidence claim paired with its verbatim quote."""

    text: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)
    source_start: int | None = Field(default=None, ge=0)
    source_end: int | None = Field(default=None, ge=0)
    verified: bool = False
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class DimensionResult(BaseModel):
    """Extraction outcome for one STAR dimension."""

    status: DimensionStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class STARDimensions(BaseModel):
    """Grouped STAR extraction results."""

    situation: DimensionResult
    task: DimensionResult
    action: DimensionResult
    result: DimensionResult


class ValidationSummary(BaseModel):
    """Aggregate quote validation summary across all dimensions."""

    all_quotes_verified: bool
    warnings: list[str] = Field(default_factory=list)


class ExtractionMetadata(BaseModel):
    """Provenance metadata for reproducibility and auditability."""

    model: str
    prompt_version: str
    extractor_version: str


class EvidenceExtractResponse(BaseModel):
    """Structured response returned by the STAR evidence extractor."""

    request_id: str | None = None
    status: Literal["completed", "failed"]
    summary: str | None = None
    dimensions: STARDimensions
    validation: ValidationSummary
    metadata: ExtractionMetadata


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]
    service: str


class ErrorDetail(BaseModel):
    """Consistent error detail payload without stack traces or secrets."""

    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error wrapper."""

    error: ErrorDetail


class RawEvidenceItem(BaseModel):
    """Unverified evidence item returned directly by an LLM."""

    text: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class RawDimensionExtraction(BaseModel):
    """Raw dimension extraction output before quote validation."""

    evidence: list[RawEvidenceItem] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    is_partial: bool = False


class RawSTARDimensions(BaseModel):
    """Raw STAR dimensions returned by an LLM."""

    situation: RawDimensionExtraction
    task: RawDimensionExtraction
    action: RawDimensionExtraction
    result: RawDimensionExtraction


class RawSTARExtraction(BaseModel):
    """Structured JSON contract expected from the LLM extractor."""

    summary: str | None = None
    dimensions: RawSTARDimensions
