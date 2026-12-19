"""Pydantic schemas for versioned STAR scoring rubrics (PRD v3.0 Section 9.2-9.3)."""

from enum import Enum
import math

from pydantic import BaseModel, Field, model_validator


class GovernanceStatus(str, Enum):
    """Content governance lifecycle status from PRD v3.0 Section 10.4."""

    DRAFT = "draft"
    REVIEW = "review"
    APPROVED = "approved"
    PUBLISHED = "published"
    RETIRED = "retired"


class RubricDimensionName(str, Enum):
    """Six evaluation dimensions defined in PRD v3.0 Section 9.2."""

    SITUATION = "situation"
    TASK = "task"
    ACTION = "action"
    RESULT = "result"
    RELEVANCE = "relevance"
    COMMUNICATION_CLARITY = "communication_clarity"


class RubricLevelDescriptor(BaseModel):
    """Written behavioral descriptor and annotated example for a 0-4 rubric level."""

    score: int = Field(..., ge=0, le=4)
    label: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    annotated_example: str = Field(..., min_length=1)


class RubricDimensionSpec(BaseModel):
    """Weight, assessment scope, and 0-4 descriptors for one rubric dimension."""

    dimension: RubricDimensionName
    weight: float = Field(..., gt=0.0, le=1.0)
    what_is_assessed: str = Field(..., min_length=1)
    levels: list[RubricLevelDescriptor] = Field(..., min_length=5, max_length=5)

    @model_validator(mode="after")
    def validate_levels_complete(self) -> "RubricDimensionSpec":
        """Ensure levels cover exact scores 0, 1, 2, 3, and 4 without duplicates."""
        scores = sorted(item.score for item in self.levels)
        if scores != [0, 1, 2, 3, 4]:
            raise ValueError(
                f"Dimension '{self.dimension.value}' must define exact levels 0..4, got {scores}."
            )
        return self


class InsufficientEvidencePolicy(BaseModel):
    """Thresholds determining when an answer cannot receive a valid overall score."""

    min_transcript_words: int = Field(..., ge=1)
    min_verified_star_dimensions: int = Field(..., ge=1, le=4)
    require_non_zero_relevance: bool = True


class STARRubric(BaseModel):
    """Versioned STAR evaluation rubric aligned with PRD v3.0."""

    rubric_version: str = Field(..., min_length=1)
    status: GovernanceStatus
    language: str = Field(default="id", min_length=2, max_length=16)
    owner: str = Field(..., min_length=1)
    reviewer: str = Field(..., min_length=1)
    reviewed_at: str = Field(..., min_length=1)
    fairness_notes: list[str] = Field(default_factory=list)
    insufficient_evidence_policy: InsufficientEvidencePolicy
    dimensions: list[RubricDimensionSpec] = Field(..., min_length=6, max_length=6)

    @model_validator(mode="after")
    def validate_dimensions_and_weights(self) -> "STARRubric":
        """Ensure all 6 dimensions are present once and weights sum to 1.0."""
        seen = {item.dimension for item in self.dimensions}
        expected = set(RubricDimensionName)
        if seen != expected:
            missing = sorted(d.value for d in expected - seen)
            raise ValueError(f"Rubric missing dimensions: {missing}")

        total_weight = sum(item.weight for item in self.dimensions)
        if not math.isclose(total_weight, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"Rubric dimension weights must sum to 1.0, got {total_weight:.6f}."
            )
        return self

    def get_dimension(self, name: RubricDimensionName) -> RubricDimensionSpec:
        """Return specification for the requested dimension."""
        for spec in self.dimensions:
            if spec.dimension == name:
                return spec
        raise KeyError(f"Dimension not found: {name.value}")
