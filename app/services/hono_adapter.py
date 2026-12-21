"""Service adapters bridging INKARIER FastAPI core logic with Hono.js strict contracts."""

from collections import OrderedDict
import json
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import LLMClient, LLMError
from app.schemas.evidence import DimensionResult, DimensionStatus, EvidenceExtractRequest
from app.schemas.hono_contract import (
    HonoEvidenceExtractionRequest,
    HonoEvidenceExtractionResponse,
    HonoEvidenceItem,
    HonoEvidenceStatus,
    HonoExtractionStatus,
    HonoInputDimension,
    HonoNextQuestionItem,
    HonoNextQuestionRequest,
    HonoNextQuestionResponse,
    HonoOutputDimension,
    HonoSessionReportRequest,
    HonoSessionReportResponse,
)
from app.schemas.rubric import RubricDimensionName
from app.schemas.scoring import OverallEvaluationStatus
from app.services.content_loader import load_rubric
from app.services.extractor import STARExtractorService
from app.services.feedback_writer import FeedbackWriterService
from app.services.json_parser import parse_json_model
from app.services.prompt_builder import (
    build_adaptive_question_prompt,
    build_session_report_prompt,
)
from app.services.scorer import score_star_evidence

logger = setup_logging()

_RINA_ADAPTIVE_SYSTEM_PROMPT = (
    "You are Rina, a professional AI interviewer. "
    "Generate exactly ONE next interview question as valid JSON only."
)
_REPORT_SYSTEM_PROMPT = (
    "You are Rina, an AI interview coach summarizing an interview session. "
    "Never invent facts or scores. Output valid JSON only."
)
_MAX_IDEMPOTENCY_CACHE = 512


class _RawSessionReportNarrative(BaseModel):
    """Structured narrative fields expected from the session report LLM."""

    summary_text: str = Field(..., min_length=1, max_length=1000)
    strengths: list[str] = Field(default_factory=list, max_length=5)
    weaknesses: list[str] = Field(default_factory=list, max_length=5)
    improvement_suggestions: list[str] = Field(default_factory=list, max_length=5)


def _normalize_language(locale: str) -> str:
    """Map BCP-47 locale ('id-ID', 'en-US') to extractor language code."""
    lowered = locale.strip().lower()
    if lowered.startswith("en"):
        return "en"
    return "id"


def _is_valid_uuid(value: str | None) -> bool:
    """Return True if value parses as a valid UUID string."""
    if not value:
        return False
    try:
        UUID(value)
        return True
    except ValueError:
        return False


def _scale_0_4_to_100(score_0_4: int) -> float:
    """Convert 0-4 rubric score into 0-100 scale expected by Hono.js."""
    return round((score_0_4 / 4.0) * 100.0, 1)


def _to_hono_status(status: DimensionStatus) -> HonoEvidenceStatus:
    """Map internal STAR DimensionStatus to Hono.js EvidenceStatus enum."""
    if status == DimensionStatus.SUPPORTED:
        return "EVIDENCE_FOUND"
    if status == DimensionStatus.PARTIAL:
        return "AMBIGUOUS"
    return "NOT_MENTIONED"


def _map_experience_to_question_level(experience_level: str) -> str:
    """Map session experience_level to Hono.js QuestionLevel enum."""
    lowered = experience_level.strip().lower()
    if lowered in {"none", "beginner", "entry"}:
        return "entry"
    if lowered == "junior":
        return "junior"
    if lowered == "intermediate":
        return "intermediate"
    return "senior"


class _BoundedIdempotencyCache:
    """In-memory bounded cache keyed by (session_id, Idempotency-Key)."""

    def __init__(self, max_entries: int = _MAX_IDEMPOTENCY_CACHE) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[tuple[str, str], HonoNextQuestionResponse] = OrderedDict()

    def get(self, session_id: str, key: str) -> HonoNextQuestionResponse | None:
        """Fetch cached response and refresh LRU order."""
        cache_key = (session_id, key)
        if cache_key not in self._store:
            return None
        self._store.move_to_end(cache_key)
        return self._store[cache_key]

    def set(self, session_id: str, key: str, value: HonoNextQuestionResponse) -> None:
        """Store response while bounding memory footprint."""
        cache_key = (session_id, key)
        self._store[cache_key] = value
        self._store.move_to_end(cache_key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)


_next_question_cache = _BoundedIdempotencyCache()


def clear_next_question_cache() -> None:
    """Clear idempotency cache (primarily for isolated tests)."""
    _next_question_cache._store.clear()


class HonoIntegrationService:
    """Executes Hono.js /internal/v1 AI endpoints using core INKARIER services."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._extractor = STARExtractorService(llm_client=llm_client, settings=settings)
        self._feedback_writer = FeedbackWriterService(
            llm_client=llm_client, settings=settings
        )

    async def extract_evidence(
        self, request: HonoEvidenceExtractionRequest
    ) -> HonoEvidenceExtractionResponse:
        """Run STAR extraction, quote verification, scoring, and feedback for Hono.js."""
        extract_req = EvidenceExtractRequest(
            request_id=request.request_id,
            question_id=None,
            question=request.question,
            language=_normalize_language(request.locale),
            transcript=request.transcript,
        )
        extraction = await self._extractor.extract(extract_req)
        rubric = load_rubric(self._settings.rubric_version)
        scoring = score_star_evidence(
            extraction=extraction,
            question_text=request.question,
            transcript=request.transcript,
            rubric=rubric,
            question_item=None,
        )
        feedback = await self._feedback_writer.write_feedback(
            question=request.question,
            extraction=extraction,
            scoring=scoring,
            request_id=request.request_id,
        )

        evidence_items: list[HonoEvidenceItem] = []
        first_verified_item: tuple[str, int, int] | None = None

        for dim_name in ("situation", "task", "action", "result"):
            dim_result: DimensionResult = getattr(extraction.dimensions, dim_name)
            dim_score = scoring.dimensions[RubricDimensionName(dim_name)]
            verified_entries = [item for item in dim_result.evidence if item.verified]

            if dim_name in request.dimensions:
                if verified_entries and dim_result.status in {
                    DimensionStatus.SUPPORTED,
                    DimensionStatus.PARTIAL,
                }:
                    for item in verified_entries:
                        if item.source_start is not None and item.source_end is not None:
                            exact_quote = request.transcript[
                                item.source_start : item.source_end
                            ]
                            start_offset = item.source_start
                            end_offset = item.source_end
                        else:
                            exact_quote = item.quote
                            idx = request.transcript.find(exact_quote)
                            start_offset = idx if idx >= 0 else None
                            end_offset = (
                                idx + len(exact_quote) if idx >= 0 else None
                            )

                        if (
                            first_verified_item is None
                            and start_offset is not None
                            and end_offset is not None
                        ):
                            first_verified_item = (exact_quote, start_offset, end_offset)

                        if (
                            dim_result.status == DimensionStatus.PARTIAL
                            and scoring.overall_status != OverallEvaluationStatus.SCORED
                        ):
                            evidence_items.append(
                                HonoEvidenceItem(
                                    dimension=dim_name,
                                    status="AMBIGUOUS",
                                    quote=None,
                                    start_offset=None,
                                    end_offset=None,
                                    rationale=dim_score.rationale,
                                )
                            )
                        else:
                            evidence_items.append(
                                HonoEvidenceItem(
                                    dimension=dim_name,
                                    status="EVIDENCE_FOUND",
                                    quote=exact_quote,
                                    start_offset=start_offset,
                                    end_offset=end_offset,
                                    rationale=dim_score.rationale,
                                )
                            )
                else:
                    evidence_items.append(
                        HonoEvidenceItem(
                            dimension=dim_name,
                            status=_to_hono_status(dim_result.status),
                            quote=None,
                            start_offset=None,
                            end_offset=None,
                            rationale=dim_score.rationale,
                        )
                    )

        for extra_dim in ("relevance", "clarity"):
            if extra_dim not in request.dimensions:
                continue
            rubric_key = (
                RubricDimensionName.RELEVANCE
                if extra_dim == "relevance"
                else RubricDimensionName.COMMUNICATION_CLARITY
            )
            extra_score = scoring.dimensions[rubric_key]
            dim_out: HonoOutputDimension = (
                "RELEVANCE" if extra_dim == "relevance" else "COMMUNICATION_CLARITY"
            )
            if extra_score.score >= 2 and first_verified_item is not None:
                quote_txt, s_off, e_off = first_verified_item
                evidence_items.append(
                    HonoEvidenceItem(
                        dimension=dim_out,
                        status="EVIDENCE_FOUND",
                        quote=quote_txt,
                        start_offset=s_off,
                        end_offset=e_off,
                        rationale=extra_score.rationale,
                    )
                )
            else:
                evidence_items.append(
                    HonoEvidenceItem(
                        dimension=dim_out,
                        status="AMBIGUOUS" if extra_score.score == 1 else "NOT_MENTIONED",
                        quote=None,
                        start_offset=None,
                        end_offset=None,
                        rationale=extra_score.rationale,
                    )
                )

        if scoring.overall_status == OverallEvaluationStatus.SCORED:
            any_partial_or_missing = any(
                getattr(extraction.dimensions, d).status != DimensionStatus.SUPPORTED
                for d in ("situation", "task", "action", "result")
            )
            extraction_status: HonoExtractionStatus = (
                "PARTIAL" if any_partial_or_missing else "COMPLETED"
            )
            overall_score: float | None = scoring.overall_percentage
        else:
            extraction_status = "INSUFFICIENT_EVIDENCE"
            overall_score = None

        dimension_scores = {
            dim.value.upper(): _scale_0_4_to_100(detail.score)
            for dim, detail in scoring.dimensions.items()
        }

        missing_aspects: list[str] = []
        for dim_name in ("situation", "task", "action", "result"):
            dim_obj: DimensionResult = getattr(extraction.dimensions, dim_name)
            if dim_obj.status != DimensionStatus.SUPPORTED:
                for msg in dim_obj.missing_information:
                    if msg not in missing_aspects:
                        missing_aspects.append(msg)
        for reason in scoring.insufficient_reasons:
            if reason not in missing_aspects:
                missing_aspects.append(reason)

        weaknesses = [
            f"{dim.value}: {detail.rationale}"
            for dim, detail in scoring.dimensions.items()
            if detail.score <= 2
        ]

        star_analysis: dict[str, Any] = {
            dim_name: {
                "status": getattr(extraction.dimensions, dim_name).status.value,
                "score_0_to_4": scoring.dimensions[RubricDimensionName(dim_name)].score,
                "rationale": scoring.dimensions[RubricDimensionName(dim_name)].rationale,
            }
            for dim_name in ("situation", "task", "action", "result")
        }

        return HonoEvidenceExtractionResponse(
            request_id=request.request_id,
            extraction_status=extraction_status,
            evidence=evidence_items,
            missing_aspects=missing_aspects,
            feedback_draft=feedback.summary,
            improvement_tips=list(feedback.improvement_actions),
            improved_example=None,
            model_manifest_version=self._llm_client.model_name,
            prompt_version=self._settings.prompt_version,
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            strengths=list(feedback.strengths),
            weaknesses=weaknesses,
            star_analysis=star_analysis,
            evaluation_version=f"{rubric.rubric_version}:{self._settings.extractor_version}",
        )

    async def generate_next_question(
        self,
        request: HonoNextQuestionRequest,
        idempotency_key: str | None = None,
    ) -> HonoNextQuestionResponse:
        """Generate exactly one adaptive interview question honoring BE invariants."""
        if idempotency_key:
            cached = _next_question_cache.get(request.session_id, idempotency_key)
            if cached is not None:
                return cached.model_copy(update={"request_id": request.request_id})

        prompt = build_adaptive_question_prompt(
            locale=request.locale,
            current_question_count=request.current_question_count,
            max_questions=request.max_questions,
            interview_context_json=json.dumps(
                request.interview_context.model_dump(), ensure_ascii=False
            ),
            candidate_profile_json=json.dumps(
                request.candidate_profile.model_dump(), ensure_ascii=False
            ),
            conversation_history_json=json.dumps(
                [item.model_dump() for item in request.conversation_history],
                ensure_ascii=False,
            ),
            prompt_version=self._settings.adaptive_prompt_version,
        )

        raw_text = await self._llm_client.generate_json(
            prompt=prompt,
            system_prompt=_RINA_ADAPTIVE_SYSTEM_PROMPT,
        )
        candidate = parse_json_model(raw_text, HonoNextQuestionItem)

        valid_turn_ids = {item.turn_id for item in request.conversation_history}
        if request.current_question_count == 0 or not request.conversation_history:
            candidate.is_follow_up = False
            candidate.parent_turn_id = None
        elif candidate.is_follow_up:
            if (
                not candidate.parent_turn_id
                or candidate.parent_turn_id not in valid_turn_ids
                or not _is_valid_uuid(candidate.parent_turn_id)
            ):
                last_turn_id = request.conversation_history[-1].turn_id
                if _is_valid_uuid(last_turn_id):
                    candidate.parent_turn_id = last_turn_id
                else:
                    candidate.is_follow_up = False
                    candidate.parent_turn_id = None
        else:
            candidate.parent_turn_id = None

        if not candidate.question_version:
            candidate.question_version = "adaptive-q-v1"

        response = HonoNextQuestionResponse(
            request_id=request.request_id,
            question=candidate,
            prompt_version=self._settings.adaptive_prompt_version,
            model_manifest_version=self._llm_client.model_name,
        )
        if idempotency_key:
            _next_question_cache.set(request.session_id, idempotency_key, response)
        return response

    async def generate_session_report(
        self, request: HonoSessionReportRequest
    ) -> HonoSessionReportResponse:
        """Aggregate turn evaluations deterministically and synthesize session report."""
        numeric_scores = [
            float(turn.overall_score)
            for turn in request.turns
            if turn.overall_score is not None
        ]
        overall_score = (
            round(sum(numeric_scores) / len(numeric_scores), 1)
            if numeric_scores
            else None
        )

        sufficient_count = sum(
            1 for turn in request.turns if turn.evaluation_status == "SUFFICIENT"
        )
        insufficient_count = sum(
            1
            for turn in request.turns
            if turn.evaluation_status == "INSUFFICIENT_EVIDENCE"
        )

        narrative: _RawSessionReportNarrative | None = None
        prompt = build_session_report_prompt(
            locale=request.locale,
            session_context_json=json.dumps(
                {
                    "target_role": request.target_role,
                    "company_name": request.company_name,
                    "experience_level": request.experience_level,
                    "interview_type": request.interview_type,
                    "total_turns": len(request.turns),
                    "scored_turns": len(numeric_scores),
                    "sufficient_turns": sufficient_count,
                    "insufficient_turns": insufficient_count,
                    "overall_score": overall_score,
                },
                ensure_ascii=False,
            ),
            turns_summary_json=json.dumps(
                [turn.model_dump() for turn in request.turns],
                ensure_ascii=False,
            ),
            prompt_version=self._settings.report_prompt_version,
        )

        try:
            raw_text = await self._llm_client.generate_json(
                prompt=prompt,
                system_prompt=_REPORT_SYSTEM_PROMPT,
            )
            narrative = parse_json_model(raw_text, _RawSessionReportNarrative)
        except LLMError as exc:
            logger.warning(
                "Session report LLM error (%s), using deterministic summary request_id=%s",
                type(exc).__name__,
                request.request_id,
            )

        if narrative is None:
            summary_text = (
                f"Sesi latihan untuk posisi {request.target_role} mencakup {len(request.turns)} pertanyaan "
                f"({sufficient_count} dengan bukti cukup, {insufficient_count} masih kurang bukti). "
                "Hasil ini merupakan simulasi latihan AI, bukan penilaian HR resmi."
            )
            strengths = (
                [f"Menyelesaikan {sufficient_count} pertanyaan dengan bukti pengalaman yang cukup."]
                if sufficient_count > 0
                else []
            )
            weaknesses = (
                [f"Sebanyak {insufficient_count} jawaban masih berstatus bukti belum cukup."]
                if insufficient_count > 0
                else []
            )
            suggestions = [
                "Lengkapi setiap cerita pengalaman dengan konteks masalah, peran pribadi, tindakan konkret, dan hasil akhir yang jelas."
            ]
        else:
            summary_text = narrative.summary_text
            strengths = narrative.strengths
            weaknesses = narrative.weaknesses
            suggestions = narrative.improvement_suggestions

        return HonoSessionReportResponse(
            request_id=request.request_id,
            overall_score=overall_score,
            dimension_scores={},
            strengths=strengths,
            weaknesses=weaknesses,
            improvement_suggestions=suggestions,
            summary_text=summary_text,
            star_analysis={
                "total_turns": len(request.turns),
                "sufficient_turns": sufficient_count,
                "insufficient_turns": insufficient_count,
            },
            evaluation_version=f"{self._settings.rubric_version}:{self._settings.extractor_version}",
            model_manifest_version=self._llm_client.model_name,
        )
