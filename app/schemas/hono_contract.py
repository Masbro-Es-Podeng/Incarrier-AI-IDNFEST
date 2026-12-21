"""Strict Pydantic schemas matching Incarier-Be-IDNFEST (Hono.js) Zod contracts."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

HonoInputDimension = Literal[
    "situation", "task", "action", "result", "relevance", "clarity"
]
HonoOutputDimension = Literal[
    "situation",
    "task",
    "action",
    "result",
    "relevance",
    "clarity",
    "SITUATION",
    "TASK",
    "ACTION",
    "RESULT",
    "RELEVANCE",
    "COMMUNICATION_CLARITY",
]
HonoEvidenceStatus = Literal[
    "EVIDENCE_FOUND", "NOT_MENTIONED", "AMBIGUOUS", "NOT_APPLICABLE"
]
HonoExtractionStatus = Literal["COMPLETED", "INSUFFICIENT_EVIDENCE", "PARTIAL"]
HonoQuestionType = Literal[
    "introduction",
    "motivation",
    "experience",
    "problem_solving",
    "collaboration",
    "communication",
    "ethics_safety",
    "situational",
]
HonoQuestionLevel = Literal["entry", "junior", "intermediate", "senior"]


class HonoEvidenceExtractionRequest(BaseModel):
    """Exact request schema sent by Hono.js evaluateEvidenceWithAi."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    turn_id: str = Field(..., min_length=1)
    attempt_id: str = Field(..., min_length=1)
    target_role: str = Field(..., min_length=1)
    company_name: str | None = None
    job_description: str | None = None
    experience_level: str | None = None
    interview_type: str | None = None
    question: str = Field(..., min_length=1)
    locale: str = Field(..., min_length=2)
    transcript: str = Field(..., min_length=1)
    transcript_version: int = Field(..., ge=1)
    question_version: str = Field(..., min_length=1)
    rubric_version: str = Field(..., min_length=1)
    model_manifest_version: str = Field(..., min_length=1)
    dimensions: list[HonoInputDimension] = Field(..., min_length=1)


class HonoEvidenceItem(BaseModel):
    """Strict evidence item expected by Hono.js verifyEvidenceExtraction."""

    model_config = ConfigDict(extra="forbid")

    dimension: HonoOutputDimension
    status: HonoEvidenceStatus
    quote: str | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None


class HonoEvidenceExtractionResponse(BaseModel):
    """Strict response schema validated by aiEvidenceExtractionResponseSchema."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    extraction_status: HonoExtractionStatus
    evidence: list[HonoEvidenceItem]
    missing_aspects: list[str] = Field(default_factory=list)
    feedback_draft: str | None = None
    improvement_tips: list[str] = Field(default_factory=list)
    improved_example: str | None = None
    model_manifest_version: str = Field(..., min_length=1)
    prompt_version: str | None = None
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_scores: dict[str, float | None] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    star_analysis: dict[str, Any] | None = None
    evaluation_version: str | None = None


class HonoRelevantEvidenceItem(BaseModel):
    """Verified evidence snippet passed inside conversation_history."""

    model_config = ConfigDict(extra="forbid")

    dimension: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)
    rationale: str | None = None


class HonoConversationHistoryItem(BaseModel):
    """Previous interview turn and evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1)
    turn_order: int = Field(..., ge=1)
    question_text: str = Field(..., min_length=1)
    question_type: str = Field(..., min_length=1)
    is_follow_up: bool
    parent_turn_id: str | None = None
    transcript: str | None = None
    evaluation_status: str | None = None
    evaluation_summary: str | None = None
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    missing_aspects: list[str]
    relevant_evidence: list[HonoRelevantEvidenceItem]


class HonoInterviewContext(BaseModel):
    """Target role and session parameters."""

    model_config = ConfigDict(extra="forbid")

    target_role: str = Field(..., min_length=1)
    company_name: str | None = None
    job_description: str | None = None
    experience_level: str = Field(..., min_length=1)
    interview_type: str = Field(..., min_length=1)
    additional_context: str | None = None


class HonoCandidateProfile(BaseModel):
    """Minimized candidate profile context."""

    model_config = ConfigDict(extra="forbid")

    education_context: str | None = None
    major: str | None = None
    work_experience: str | None = None
    organization_experience: str | None = None
    project_experience: str | None = None
    highlighted_skills: list[str]


class HonoNextQuestionRequest(BaseModel):
    """Exact request schema sent by Hono.js generateNextQuestionWithAi."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    locale: str = Field(..., min_length=2)
    max_questions: int = Field(..., ge=1, le=30)
    current_question_count: int = Field(..., ge=0, le=30)
    interview_context: HonoInterviewContext
    candidate_profile: HonoCandidateProfile
    conversation_history: list[HonoConversationHistoryItem]


class HonoNextQuestionItem(BaseModel):
    """Single adaptive question object required by Hono.js."""

    model_config = ConfigDict(extra="forbid")

    question_text: str = Field(..., min_length=1)
    question_type: HonoQuestionType
    level: HonoQuestionLevel
    competency_tags: list[str] = Field(default_factory=list)
    probes: list[str] = Field(default_factory=list)
    is_follow_up: bool
    parent_turn_id: str | None = None
    question_version: str | None = None

    @model_validator(mode="after")
    def strip_strings(self) -> "HonoNextQuestionItem":
        """Normalize text fields and remove blank tags/probes."""
        self.question_text = self.question_text.strip()
        if not self.question_text:
            raise ValueError("question_text must not be blank.")
        self.competency_tags = [t.strip() for t in self.competency_tags if t and t.strip()]
        self.probes = [p.strip() for p in self.probes if p and p.strip()][:3]
        return self


class HonoNextQuestionResponse(BaseModel):
    """Strict response schema validated by aiNextQuestionResponseSchema."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    question: HonoNextQuestionItem
    prompt_version: str | None = None
    model_manifest_version: str | None = None


class HonoSessionTurnInput(BaseModel):
    """Turn summary input for session-level report generation."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1)
    turn_order: int = Field(..., ge=1)
    question_text: str = Field(..., min_length=1)
    transcript: str | None = None
    evaluation_status: str | None = None
    overall_score: float | None = None


class HonoSessionReportRequest(BaseModel):
    """Exact request schema sent by Hono.js generateSessionReportWithAi."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    target_role: str = Field(..., min_length=1)
    company_name: str | None = None
    experience_level: str = Field(..., min_length=1)
    interview_type: str = Field(..., min_length=1)
    locale: str = Field(..., min_length=2)
    turns: list[HonoSessionTurnInput]


class HonoSessionReportResponse(BaseModel):
    """Strict response schema validated by aiSessionReportResponseSchema."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    overall_score: float | None = Field(default=None, ge=0.0, le=100.0)
    dimension_scores: dict[str, float | None] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)
    summary_text: str | None = None
    star_analysis: dict[str, Any] | None = None
    evaluation_version: str | None = None
    model_manifest_version: str | None = None
