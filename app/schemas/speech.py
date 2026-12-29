"""Pydantic schemas for internal TTS and STT speech endpoints."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TTSSynthesizeRequest(BaseModel):
    """Request payload for synthesizing text to MP3 audio."""

    text: str = Field(min_length=1, description="Text to convert to speech.")
    language: Literal["id", "en", "id-ID", "en-US"] = "id-ID"
    rate: float = Field(default=1.0, ge=0.5, le=2.0)
    voice: str | None = Field(default=None, max_length=80)

    @field_validator("text")
    @classmethod
    def strip_and_validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace only.")
        return cleaned


class STTTranscribeResponse(BaseModel):
    """Response payload for transcribing user audio to text."""

    transcript: str
    language: Literal["id", "en"]
    provider: str
    model: str
    duration_seconds: float | None = None
    confidence: float | None = None
