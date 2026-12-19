"""Pydantic schemas for grounded Rina interview feedback (PRD v3.0 Section 6.9 & 9.1)."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class RawFeedbackOutput(BaseModel):
    """Structured JSON output expected from the feedback writer LLM."""

    summary: str = Field(..., min_length=1, max_length=600)
    strengths: list[str] = Field(default_factory=list, max_length=3)
    improvement_actions: list[str] = Field(..., min_length=1, max_length=2)
    closing_note: str = Field(..., min_length=1, max_length=400)

    @field_validator("summary", "closing_note")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only text fields."""
        if not value.strip():
            raise ValueError("Text field must not be blank.")
        return value.strip()

    @field_validator("strengths", "improvement_actions")
    @classmethod
    def clean_items(cls, items: list[str]) -> list[str]:
        """Strip whitespace and drop blank items while preserving non-empty entries."""
        cleaned = [item.strip() for item in items if item and item.strip()]
        return cleaned

    @field_validator("improvement_actions")
    @classmethod
    def require_one_to_two_actions(cls, items: list[str]) -> list[str]:
        """Enforce PRD 6.9 requirement of 1-2 prioritized improvement actions."""
        if not 1 <= len(items) <= 2:
            raise ValueError("improvement_actions must contain 1 or 2 non-empty items.")
        return items


class FeedbackResult(BaseModel):
    """Validated feedback returned to backend/user with provenance."""

    summary: str
    strengths: list[str] = Field(default_factory=list)
    improvement_actions: list[str] = Field(..., min_length=1, max_length=2)
    closing_note: str
    cited_quotes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    source: Literal["llm_validated", "deterministic_fallback"]
    feedback_prompt_version: str
    validation_warnings: list[str] = Field(default_factory=list)
