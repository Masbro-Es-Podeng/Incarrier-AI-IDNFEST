"""Pydantic schemas for Review, Summary, Instructor/Mistakes, and Tracking features."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

MistakeCode = Literal[
    "MISSING_STAR_DIMENSION",
    "TEAM_ONLY_CONTRIBUTION",
    "VAGUE_OR_UNMEASURED_RESULT",
    "OFF_TOPIC_OR_LOW_RELEVANCE",
    "TOO_SHORT_OR_INCOMPLETE",
    "WEAK_STRUCTURE_CLARITY",
    "EXCESSIVE_FILLER_WORDS",
]
TrendLabel = Literal["improving", "stable", "declining", "insufficient_data"]
MasteryLevel = Literal[
    "not_started", "beginner", "developing", "proficient", "strong"
]
ReadinessLevel = Literal[
    "not_ready",
    "building_foundation",
    "almost_ready",
    "interview_ready",
    "insufficient_data",
]
CoachingSource = Literal["llm_validated", "deterministic_fallback"]
SummaryStyle = Literal["brief", "detailed", "bullet_points"]


class FeatureMetadata(BaseModel):
    """Provenance metadata for AI feature responses."""

    model: str
    prompt_version: str | None = None
    rubric_version: str
    extractor_version: str


class RealtimeDataProvenance(BaseModel):
    """Explicit lineage showing output is computed from actual realtime data."""

    data_source: Literal["realtime_actual_data"] = "realtime_actual_data"
    evaluated_at: datetime
    captured_at: datetime | None = None
    is_final: bool = True
    records_processed: int = Field(..., ge=0)
    verified_quotes_count: int = Field(default=0, ge=0)
    unverified_quotes_discarded: int = Field(default=0, ge=0)
    grounded_only: bool = True


class MistakeItem(BaseModel):
    """Diagnostic mistake item grounded in verified evidence and rubric scores."""

    code: MistakeCode
    dimension: str
    severity: Literal["high", "medium", "low"]
    title: str
    explanation: str
    evidence_excerpt: str | None = None
    correction_instruction: str
    before_after_template: str


class TurnDataInput(BaseModel):
    """Actual turn data for multi-turn review or summary."""

    turn_id: str | None = None
    question_id: str | None = None
    question: str | None = None
    transcript: str | None = None
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    evaluation_status: str | None = None
    verified_quotes: list[str] = Field(default_factory=list)


def _validate_single_or_turns(
    question_id: str | None,
    question: str | None,
    transcript: str | None,
    turns: list[TurnDataInput],
) -> None:
    """Validate that either a single transcript+question or non-empty turns are supplied."""
    has_transcript = bool(transcript and transcript.strip())
    has_question = bool(question and question.strip()) or bool(
        question_id and question_id.strip()
    )
    if turns:
        return
    if has_transcript and has_question:
        return
    if has_transcript and not has_question:
        raise ValueError("Either 'question' or 'question_id' must be provided with 'transcript'.")
    raise ValueError(
        "Provide either 'transcript' with ('question' or 'question_id'), or non-empty 'turns'."
    )


class ReviewRequest(BaseModel):
    """Request payload for comprehensive answer/session Review."""

    request_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    target_role: str = Field(default="General", min_length=1, max_length=120)
    language: str = Field(default="id", min_length=2, max_length=16)
    question_id: str | None = Field(default=None, max_length=128)
    question: str | None = Field(default=None, max_length=2000)
    transcript: str | None = Field(default=None, max_length=12000)
    turns: list[TurnDataInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_input(self) -> "ReviewRequest":
        _validate_single_or_turns(
            self.question_id, self.question, self.transcript, self.turns
        )
        return self


class DimensionReviewItem(BaseModel):
    """Per-dimension review breakdown grounded in actual rubric scores."""

    dimension: str
    score_0_to_4: float | None = None
    score_0_to_100: float | None = None
    status: str
    rating_label: str
    verified_quotes: list[str] = Field(default_factory=list)
    comment: str


class ReviewResponse(BaseModel):
    """Structured review result for a single answer or full interview session."""

    request_id: str | None = None
    session_id: str | None = None
    verdict: Literal["READY", "NEEDS_IMPROVEMENT", "INSUFFICIENT_EVIDENCE"]
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_reviews: list[DimensionReviewItem]
    strengths: list[str]
    improvement_areas: list[str]
    detected_mistakes: list[MistakeItem]
    actionable_checklist: list[str]
    review_narrative: str
    source: CoachingSource
    limitations: list[str]
    validation_warnings: list[str] = Field(default_factory=list)
    data_provenance: RealtimeDataProvenance
    metadata: FeatureMetadata


class SummaryRequest(BaseModel):
    """Request payload for Ringkasan (Summary) generation."""

    request_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    target_role: str = Field(default="General", min_length=1, max_length=120)
    language: str = Field(default="id", min_length=2, max_length=16)
    style: SummaryStyle = "brief"
    question_id: str | None = Field(default=None, max_length=128)
    question: str | None = Field(default=None, max_length=2000)
    transcript: str | None = Field(default=None, max_length=12000)
    turns: list[TurnDataInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_input(self) -> "SummaryRequest":
        _validate_single_or_turns(
            self.question_id, self.question, self.transcript, self.turns
        )
        return self


class SummaryMetrics(BaseModel):
    """Deterministic aggregate metrics included in summary output."""

    total_turns: int
    scored_turns: int
    insufficient_turns: int
    average_score: float | None = None
    strongest_dimension: str | None = None
    weakest_dimension: str | None = None


class SummaryResponse(BaseModel):
    """Structured summary output strictly grounded in actual turn data."""

    request_id: str | None = None
    session_id: str | None = None
    style: SummaryStyle
    executive_summary: str
    key_points: list[str]
    verified_highlights: list[str]
    top_gaps: list[str]
    next_focus: str
    metrics: SummaryMetrics
    source: CoachingSource
    validation_warnings: list[str] = Field(default_factory=list)
    data_provenance: RealtimeDataProvenance
    metadata: FeatureMetadata


class InstructorRequest(BaseModel):
    """Request payload for AI Instructor & mistake diagnostics."""

    request_id: str | None = Field(default=None, max_length=128)
    turn_id: str | None = Field(default=None, max_length=128)
    question_id: str | None = Field(default=None, max_length=128)
    question: str | None = Field(default=None, max_length=2000)
    transcript: str = Field(..., min_length=1, max_length=12000)
    target_role: str = Field(default="General", min_length=1, max_length=120)
    experience_level: str = Field(default="entry", min_length=1, max_length=32)
    language: str = Field(default="id", min_length=2, max_length=16)
    user_question: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_input(self) -> "InstructorRequest":
        if not self.transcript.strip():
            raise ValueError("transcript must not be empty or whitespace only.")
        has_question = bool(self.question and self.question.strip()) or bool(
            self.question_id and self.question_id.strip()
        )
        if not has_question:
            raise ValueError("Either 'question' or 'question_id' must be provided.")
        return self


class InstructorResponse(BaseModel):
    """Instructor diagnostics with detected mistakes and honest improvement template."""

    request_id: str | None = None
    turn_id: str | None = None
    overall_status: str
    overall_score: float | None = None
    mistakes: list[MistakeItem]
    mistake_count_by_severity: dict[str, int]
    instructor_guidance: str
    step_by_step_fix: list[str]
    practice_drill: str
    answer_structure_template: str
    source: CoachingSource
    validation_warnings: list[str] = Field(default_factory=list)
    data_provenance: RealtimeDataProvenance
    metadata: FeatureMetadata


class TrackingRecordInput(BaseModel):
    """Single historical or realtime evaluation record for progress tracking."""

    record_id: str = Field(..., min_length=1)
    record_type: Literal[
        "interview_turn", "interview_session", "learning_test"
    ] = "interview_session"
    recorded_at: datetime
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    evaluation_status: str | None = None
    mistake_codes: list[str] = Field(default_factory=list)
    duration_seconds: float | None = Field(default=None, ge=0.0)


class TrackingAnalyzeRequest(BaseModel):
    """Request payload for longitudinal progress tracking analysis."""

    request_id: str | None = Field(default=None, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    target_role: str = Field(default="General", min_length=1, max_length=120)
    language: str = Field(default="id", min_length=2, max_length=16)
    records: list[TrackingRecordInput] = Field(..., min_length=1, max_length=200)


class TrackingScoreSummary(BaseModel):
    """Aggregate score movement across scored tracking records."""

    latest_score: float | None = None
    earliest_score: float | None = None
    average_score: float | None = None
    best_score: float | None = None
    lowest_score: float | None = None
    delta_from_start: float | None = None
    recent_vs_previous_delta: float | None = None


class DimensionProgressItem(BaseModel):
    """Progress stats for one interview rubric dimension."""

    dimension: str
    attempts: int
    average_score: float
    latest_score: float
    delta: float | None = None
    mastery_level: MasteryLevel
    trend: TrendLabel


class RecurringMistakeItem(BaseModel):
    """Frequency and status of a recurring mistake code."""

    code: str
    occurrences: int
    percentage_of_records: float
    status: Literal["persistent", "occasional", "improving"]


class TrackingTimelinePoint(BaseModel):
    """Chronological timeline entry for UI charts."""

    record_id: str
    recorded_at: datetime
    record_type: str
    overall_score: float | None = None
    evaluation_status: str | None = None


class TrackingAnalyzeResponse(BaseModel):
    """Deterministic progress tracking analytics derived from actual records."""

    request_id: str | None = None
    user_id: str
    target_role: str
    total_records: int
    scored_records: int
    insufficient_records: int
    trend: TrendLabel
    score_summary: TrackingScoreSummary
    dimension_progress: list[DimensionProgressItem]
    strongest_dimensions: list[str]
    weakest_dimensions: list[str]
    recurring_mistakes: list[RecurringMistakeItem]
    readiness_level: ReadinessLevel
    recommended_focus_dimensions: list[str]
    timeline: list[TrackingTimelinePoint]
    insights: list[str]
    data_provenance: RealtimeDataProvenance
