"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the INKARIER AI service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_name: str = Field(default="inkarier-ai")
    log_level: str = Field(default="INFO")

    llm_provider: str = Field(default="mock")
    llm_model: str = Field(default="mock-star-extractor")
    llm_api_key: SecretStr = Field(default=SecretStr(""))
    llm_base_url: str = Field(default="")
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    extractor_version: str = Field(default="0.1.0")
    prompt_version: str = Field(default="star_extraction_v2")
    feedback_prompt_version: str = Field(default="feedback_writer_v1")
    adaptive_prompt_version: str = Field(default="adaptive_next_question_v1")
    report_prompt_version: str = Field(default="session_report_v1")
    coaching_prompt_version: str = Field(default="coaching_assistant_v1")
    learning_path_prompt_version: str = Field(default="learning_path_test_v1")
    rubric_version: str = Field(default="rubric_star_v1")
    max_transcript_chars: int = Field(default=12000, gt=0)
    internal_api_key: SecretStr = Field(default=SecretStr(""))

    # Text-to-Speech (free Neural TTS via edge-tts or mock)
    tts_provider: str = Field(default="edge")
    tts_voice_id: str = Field(default="id-ID-GadisNeural")
    tts_voice_en: str = Field(default="en-US-JennyNeural")
    tts_max_chars: int = Field(default=1500, gt=0)
    tts_timeout_seconds: float = Field(default=20.0, gt=0)

    # Speech-to-Text (free Gemini multimodal, Groq Whisper, openai_compatible, or mock)
    stt_provider: str = Field(default="gemini")
    stt_model: str = Field(default="gemini-3.1-flash-lite")
    stt_api_key: SecretStr = Field(default=SecretStr(""))
    stt_base_url: str = Field(default="")
    stt_max_audio_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    stt_timeout_seconds: float = Field(default=30.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
