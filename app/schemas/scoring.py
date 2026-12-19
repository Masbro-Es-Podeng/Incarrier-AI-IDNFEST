"""Pydantic schemas for deterministic STAR scoring and curated probe selection."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.evidence import DimensionStatus
from app.schemas.question_bank import ProbeDimension
from app.schemas.rubric import GovernanceStatus, RubricDimensionName


class OverallEvaluationStatus(str, Enum):
    """Top-level deterministic evaluation status (PRD v3.0 Section 9.3)."""

    SCORED = "SCORED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID = "INVALID"


class DimensionScore(BaseModel):
    """Deterministic score breakdown for a single rubric dimension."""

    dimension: RubricDimensionName
    score: int = Field(..., ge=0, le=4)
    max_score: int = Field(default=4, ge=4, le=4)
    weight: float = Field(..., gt=0.0, le=1.0)
    weighted_points: float = Field(..., ge=0.0, le=4.0)
    level_label: str
    evidence_status: DimensionStatus | None = None
    verified_quotes: list[str] = Field(default_factory=list)
    rationale: str


class ProbeSuggestion(BaseModel):
    """Curated follow-up probe selected deterministically from the question bank."""

    probe_id: str
    dimension: ProbeDimension
    prompt: str
    reason: str
    source: Literal["curated_question_bank", "curated_fallback"]


class ScoringResult(BaseModel):
    """Deterministic scoring output separated from LLM extraction."""

    overall_status: OverallEvaluationStatus
    overall_score: float | None = Field(default=None, ge=0.0, le=4.0)
    overall_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    rubric_version: str
    rubric_status: GovernanceStatus
    insufficient_reasons: list[str] = Field(default_factory=list)
    dimensions: dict[RubricDimensionName, DimensionScore]
    suggested_probe: ProbeSuggestion | None = None
