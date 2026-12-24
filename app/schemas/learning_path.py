"""Pydantic schemas for Realtime Actual-Data Assessment and Learning Path Generator/Grader."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.coaching import (
    CoachingSource,
    FeatureMetadata,
    MistakeItem,
    RealtimeDataProvenance,
    TrendLabel,
)
from app.schemas.scoring import ProbeSuggestion

TestType = Literal["multiple_choice", "error_spotting", "star_scenario"]
ExperienceLevel = Literal["entry", "junior", "intermediate", "senior"]


class RealtimeTelemetry(BaseModel):
    """Actual client-side delivery telemetry captured during an interview turn."""

    source_modality: Literal["voice", "text"] = "voice"
    speaking_duration_seconds: float | None = Field(default=None, ge=0.0)
    response_latency_ms: int | None = Field(default=None, ge=0)
    pause_count: int | None = Field(default=None, ge=0)
    transcript_edited: bool = False


class RealtimePreviousTurn(BaseModel):
    """Prior turn summary in the active session for cumulative realtime tracking."""

    turn_id: str = Field(..., min_length=1)
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    evaluation_status: str | None = None
    dimension_scores: dict[str, float] = Field(default_factory=dict)


class RealtimeAssessmentRequest(BaseModel):
    """Request payload for realtime actual-data assessment of one turn."""

    request_id: str | None = Field(default=None, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    turn_id: str = Field(..., min_length=1, max_length=128)
    question_id: str | None = Field(default=None, max_length=128)
    question: str | None = Field(default=None, max_length=2000)
    transcript: str = Field(..., min_length=1, max_length=12000)
    language: str = Field(default="id", min_length=2, max_length=16)
    target_role: str = Field(default="General", min_length=1, max_length=120)
    captured_at: datetime | None = None
    is_final: bool = True
    telemetry: RealtimeTelemetry | None = None
    previous_turns: list[RealtimePreviousTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_input(self) -> "RealtimeAssessmentRequest":
        if not self.transcript.strip():
            raise ValueError("transcript must not be empty or whitespace only.")
        has_question = bool(self.question and self.question.strip()) or bool(
            self.question_id and self.question_id.strip()
        )
        if not has_question:
            raise ValueError("Either 'question' or 'question_id' must be provided.")
        return self


class DimensionRealtimeScore(BaseModel):
    """Realtime rubric score for a single dimension."""

    dimension: str
    score_0_to_4: int = Field(..., ge=0, le=4)
    score_0_to_100: float = Field(..., ge=0.0, le=100.0)
    status: str
    level_label: str
    verified_quotes: list[str]
    rationale: str


class RealtimeDeliveryMetrics(BaseModel):
    """Objective delivery metrics measured from the actual transcript and telemetry."""

    word_count: int
    speaking_duration_seconds: float | None = None
    words_per_minute: float | None = None
    pacing_status: Literal["too_slow", "optimal", "too_fast", "not_measured"]
    filler_word_count: int
    filler_words_found: list[str]
    filler_ratio_percent: float
    star_coverage_ratio: float
    response_latency_ms: int | None = None
    pause_count: int | None = None


class RealtimeSessionSnapshot(BaseModel):
    """Live session progression combining previous turns with the current turn."""

    session_turn_count: int
    scored_turn_count: int
    live_session_average_score: float | None = None
    delta_vs_previous_turn: float | None = None
    live_trend: TrendLabel


class RealtimeAssessmentResponse(BaseModel):
    """Realtime evaluation response anchored in actual transcript and telemetry."""

    request_id: str | None = None
    session_id: str
    turn_id: str
    assessment_status: Literal[
        "SCORED", "INSUFFICIENT_EVIDENCE", "INVALID", "STREAMING_PARTIAL"
    ]
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    rubric_score_0_to_4: float | None = Field(default=None, ge=0.0, le=4.0)
    dimension_scores: dict[str, DimensionRealtimeScore]
    delivery_metrics: RealtimeDeliveryMetrics
    live_mistakes: list[MistakeItem]
    suggested_probe: ProbeSuggestion | None = None
    session_snapshot: RealtimeSessionSnapshot
    data_provenance: RealtimeDataProvenance
    metadata: FeatureMetadata


class TestOption(BaseModel):
    """Single answer choice for multiple_choice or error_spotting items."""

    option_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class LearningPathTestItem(BaseModel):
    """Generated or graded test item inside a Learning Path module."""

    item_id: str = Field(..., min_length=1)
    test_type: TestType
    target_dimension: str = Field(..., min_length=1)
    difficulty: ExperienceLevel = "entry"
    prompt: str = Field(..., min_length=1)
    context_excerpt: str | None = None
    options: list[TestOption] = Field(default_factory=list)
    correct_option_id: str | None = None
    explanation: str = Field(..., min_length=1)
    expected_elements: list[str] = Field(default_factory=list)
    points: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_item_structure(self) -> "LearningPathTestItem":
        if self.test_type in {"multiple_choice", "error_spotting"}:
            if len(self.options) < 2:
                raise ValueError(
                    f"{self.test_type} item '{self.item_id}' must have at least 2 options."
                )
            option_ids = {opt.option_id for opt in self.options}
            if (
                self.correct_option_id is not None
                and self.correct_option_id not in option_ids
            ):
                raise ValueError(
                    f"{self.test_type} item '{self.item_id}' must specify a valid correct_option_id."
                )
        elif self.test_type == "star_scenario":
            if not self.expected_elements:
                raise ValueError(
                    f"star_scenario item '{self.item_id}' must define non-empty expected_elements."
                )
        return self


class LearningPathModule(BaseModel):
    """Targeted practice module containing learning goals and test items."""

    module_id: str = Field(..., min_length=1)
    order: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    target_dimension: str = Field(..., min_length=1)
    priority: Literal["high", "medium", "low"]
    objective: str = Field(..., min_length=1)
    estimated_minutes: int = Field(..., ge=5, le=180)
    pass_threshold_score: float = Field(default=70.0, ge=0.0, le=100.0)
    practice_tips: list[str] = Field(default_factory=list)
    test_items: list[LearningPathTestItem] = Field(..., min_length=1)


class LearningPathGenerateRequest(BaseModel):
    """Request payload for personalized Learning Path and test generation."""

    request_id: str | None = Field(default=None, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    target_role: str = Field(..., min_length=1, max_length=120)
    experience_level: ExperienceLevel = "entry"
    language: str = Field(default="id", min_length=2, max_length=16)
    weak_dimensions: list[str] = Field(default_factory=list)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    recurring_mistakes: list[str] = Field(default_factory=list)
    max_modules: int = Field(default=3, ge=1, le=6)
    questions_per_module: int = Field(default=3, ge=1, le=5)
    include_test_types: list[TestType] = Field(
        default_factory=lambda: ["multiple_choice", "error_spotting", "star_scenario"],
        min_length=1,
    )
    redact_answer_keys: bool = False


class LearningPathGenerateResponse(BaseModel):
    """Generated Learning Path with practice modules and assessment items."""

    request_id: str | None = None
    path_id: str
    target_role: str
    experience_level: ExperienceLevel
    language: str
    summary: str
    focus_dimensions: list[str]
    estimated_total_minutes: int
    modules: list[LearningPathModule]
    answer_key_token: str | None = None
    source: CoachingSource
    metadata: FeatureMetadata


class TestAnswerSubmission(BaseModel):
    """Candidate answer submission for a single Learning Path test item."""

    item_id: str = Field(..., min_length=1)
    selected_option_id: str | None = None
    answer_text: str | None = Field(default=None, max_length=12000)
    time_spent_seconds: float | None = Field(default=None, ge=0.0)


class LearningPathGradeRequest(BaseModel):
    """Request payload for grading a completed Learning Path module test."""

    request_id: str | None = Field(default=None, max_length=128)
    path_id: str = Field(..., min_length=1, max_length=128)
    module_id: str = Field(..., min_length=1, max_length=128)
    pass_threshold_score: float = Field(default=70.0, ge=0.0, le=100.0)
    language: str = Field(default="id", min_length=2, max_length=16)
    answer_key_token: str | None = None
    items: list[LearningPathTestItem] = Field(..., min_length=1)
    submissions: list[TestAnswerSubmission] = Field(..., min_length=1)


class GradedTestItemResult(BaseModel):
    """Grading outcome for one test item."""

    item_id: str
    test_type: TestType
    target_dimension: str
    earned_points: float
    max_points: int
    is_correct: bool | None = None
    status: Literal[
        "CORRECT", "INCORRECT", "SCORED", "INSUFFICIENT_EVIDENCE", "UNANSWERED"
    ]
    feedback: str
    verified_quotes: list[str] = Field(default_factory=list)
    mistakes: list[MistakeItem] = Field(default_factory=list)


class LearningPathGradeResponse(BaseModel):
    """Module test grading result grounded in actual answers."""

    request_id: str | None = None
    path_id: str
    module_id: str
    earned_points: float
    max_points: int
    score_percentage: float
    passed: bool
    pass_threshold_score: float
    item_results: list[GradedTestItemResult]
    weak_dimensions_remaining: list[str]
    detected_mistakes: list[MistakeItem]
    next_recommendation: str
    data_provenance: RealtimeDataProvenance
    metadata: FeatureMetadata
