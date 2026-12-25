"""Pydantic schemas for end-to-end interview answer evaluation."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.evidence import EvidenceExtractResponse
from app.schemas.feedback import FeedbackResult
from app.schemas.scoring import ScoringResult


class InterviewEvaluateOptions(BaseModel):
    """Optional switches for the full interview evaluation pipeline."""

    include_summary: bool = True
    include_feedback: bool = True


class InterviewEvaluateRequest(BaseModel):
    """Request payload sent by Hono.js backend for full STAR evaluation."""

    request_id: str | None = Field(default=None, max_length=128)
    turn_id: str | None = Field(default=None, max_length=128)
    question_id: str | None = Field(default=None, max_length=128)
    question: str | None = Field(default=None, max_length=2000)
    language: str = Field(default="id", min_length=2, max_length=16)
    transcript: str = Field(..., min_length=1, max_length=12000)
    source_modality: Literal["voice", "text"] = "text"
    transcript_edited: bool = False
    options: InterviewEvaluateOptions = Field(default_factory=InterviewEvaluateOptions)

    @model_validator(mode="after")
    def validate_question_and_transcript(self) -> "InterviewEvaluateRequest":
        """Ensure transcript is non-blank and either question or question_id is given."""
        if not self.transcript.strip():
            raise ValueError("transcript must not be empty or whitespace only.")
        if not self.language.strip():
            raise ValueError("language must not be empty or whitespace only.")

        has_question = bool(self.question and self.question.strip())
        has_question_id = bool(self.question_id and self.question_id.strip())
        if not has_question and not has_question_id:
            raise ValueError("Either 'question' or 'question_id' must be provided.")
        if self.question is not None and not self.question.strip():
            self.question = None
        return self


class InterviewEvaluationMetadata(BaseModel):
    """Full provenance metadata for reproducibility across model, prompt, and rubric."""

    model: str
    prompt_version: str
    feedback_prompt_version: str
    rubric_version: str
    question_bank_version: str | None = None
    question_version: str | None = None
    extractor_version: str
    source_modality: Literal["voice", "text"]
    transcript_edited: bool


class InterviewEvaluateResponse(BaseModel):
    """Combined evidence, deterministic scoring, probe, and feedback response."""

    request_id: str | None = None
    turn_id: str | None = None
    question_id: str | None = None
    status: Literal["completed", "failed"]
    evidence: EvidenceExtractResponse
    scoring: ScoringResult
    feedback: FeedbackResult | None = None
    metadata: InterviewEvaluationMetadata
