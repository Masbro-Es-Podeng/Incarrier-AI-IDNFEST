"""Pydantic schemas for curated interview question bank and probes (PRD v3.0 Section 6.7)."""

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from app.schemas.rubric import GovernanceStatus


class QuestionType(str, Enum):
    """Curated question categories from PRD v3.0 Section 6.7."""

    PERKENALAN = "perkenalan"
    MOTIVASI = "motivasi"
    PENGALAMAN_PROYEK = "pengalaman_proyek"
    PEMECAHAN_MASALAH = "pemecahan_masalah"
    KOLABORASI = "kolaborasi"
    KOMUNIKASI = "komunikasi"
    ETIKA_KEAMANAN = "etika_keamanan"
    SITUASIONAL = "situasional"


class ProbeDimension(str, Enum):
    """STAR dimensions targeted by curated follow-up probes."""

    SITUATION = "situation"
    TASK = "task"
    ACTION = "action"
    RESULT = "result"


class CuratedProbe(BaseModel):
    """Human-reviewed follow-up probe for when evidence in a STAR dimension is lacking."""

    probe_id: str = Field(..., min_length=1)
    dimension: ProbeDimension
    prompt: str = Field(..., min_length=1)
    purpose: str = Field(..., min_length=1)


class QuestionItem(BaseModel):
    """Single curated interview question with tags, keywords, and probes."""

    question_id: str = Field(..., min_length=1)
    language: str = Field(default="id", min_length=2, max_length=16)
    role_tags: list[str] = Field(..., min_length=1)
    competency_tags: list[str] = Field(..., min_length=1)
    level: str = Field(default="entry_level", min_length=1)
    question_type: QuestionType
    question: str = Field(..., min_length=1)
    expected_keywords: list[str] = Field(..., min_length=1)
    probes: dict[ProbeDimension, CuratedProbe]
    rubric_version: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    status: GovernanceStatus
    source: str = Field(..., min_length=1)
    owner: str = Field(..., min_length=1)
    reviewed_at: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_probes_match_dimensions(self) -> "QuestionItem":
        """Ensure each question defines curated probes for all four STAR dimensions."""
        expected = set(ProbeDimension)
        if set(self.probes.keys()) != expected:
            missing = sorted(d.value for d in expected - set(self.probes.keys()))
            raise ValueError(
                f"Question '{self.question_id}' missing probes for: {missing}"
            )
        for dim_key, probe in self.probes.items():
            if probe.dimension != dim_key:
                raise ValueError(
                    f"Question '{self.question_id}' probe key '{dim_key.value}' "
                    f"mismatches probe.dimension '{probe.dimension.value}'."
                )
        return self


class QuestionBank(BaseModel):
    """Versioned collection of curated interview questions."""

    bank_version: str = Field(..., min_length=1)
    language: str = Field(default="id", min_length=2, max_length=16)
    status: GovernanceStatus
    questions: list[QuestionItem] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "QuestionBank":
        """Reject duplicate question_id or probe_id entries across the bank."""
        seen_questions: set[str] = set()
        seen_probes: set[str] = set()
        for item in self.questions:
            if item.question_id in seen_questions:
                raise ValueError(f"Duplicate question_id: {item.question_id}")
            seen_questions.add(item.question_id)

            for probe in item.probes.values():
                if probe.probe_id in seen_probes:
                    raise ValueError(f"Duplicate probe_id: {probe.probe_id}")
                seen_probes.add(probe.probe_id)
        return self

    def get_by_id(self, question_id: str) -> QuestionItem | None:
        """Look up a question by its ID."""
        for item in self.questions:
            if item.question_id == question_id:
                return item
        return None
