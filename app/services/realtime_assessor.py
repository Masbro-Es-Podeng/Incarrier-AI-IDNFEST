"""Realtime actual-data interview assessment service."""

from datetime import datetime, timezone

from app.core.config import Settings
from app.llm.base import LLMClient
from app.schemas.coaching import (
    FeatureMetadata,
    RealtimeDataProvenance,
    TrendLabel,
)
from app.schemas.evidence import EvidenceExtractRequest
from app.schemas.learning_path import (
    DimensionRealtimeScore,
    RealtimeAssessmentRequest,
    RealtimeAssessmentResponse,
    RealtimeDeliveryMetrics,
    RealtimeSessionSnapshot,
)
from app.schemas.rubric import RubricDimensionName
from app.schemas.scoring import OverallEvaluationStatus
from app.services.coaching_service import (
    count_quote_verification,
    detect_filler_words,
    detect_mistakes,
)
from app.services.content_loader import find_question, load_rubric
from app.services.extractor import STARExtractorService
from app.services.interview_evaluator import QuestionResolutionError
from app.services.scorer import score_star_evidence


def _compute_pacing(
    word_count: int, speaking_duration_seconds: float | None
) -> tuple[float | None, str]:
    """Compute words-per-minute strictly when positive duration telemetry is provided."""
    if speaking_duration_seconds is None or speaking_duration_seconds <= 0:
        return None, "not_measured"
    wpm = round(word_count / (speaking_duration_seconds / 60.0), 1)
    if wpm < 90.0:
        return wpm, "too_slow"
    if wpm <= 165.0:
        return wpm, "optimal"
    return wpm, "too_fast"


def _compute_live_trend(scores: list[float]) -> TrendLabel:
    if len(scores) < 2:
        return "insufficient_data"
    delta = scores[-1] - scores[0]
    if delta >= 5.0:
        return "improving"
    if delta <= -5.0:
        return "declining"
    return "stable"


class RealtimeAssessorService:
    """Evaluates live interview turns strictly from actual transcript and telemetry."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._extractor = STARExtractorService(llm_client=llm_client, settings=settings)

    async def assess(
        self, request: RealtimeAssessmentRequest
    ) -> RealtimeAssessmentResponse:
        """Run realtime STAR extraction, objective delivery measurement, and session rollup."""
        question_item = find_question(
            question_id=request.question_id,
            bank_version=self._settings.question_bank_version,
        )
        question_text = request.question or (
            question_item.question if question_item is not None else None
        )
        if not question_text:
            raise QuestionResolutionError(
                f"Question text missing and question_id '{request.question_id}' was not found."
            )

        extraction = await self._extractor.extract(
            EvidenceExtractRequest(
                request_id=request.request_id,
                question_id=request.question_id,
                question=question_text,
                language=request.language,
                transcript=request.transcript,
            )
        )
        rubric_version = (
            question_item.rubric_version
            if question_item is not None
            else self._settings.rubric_version
        )
        rubric = load_rubric(rubric_version)
        scoring = score_star_evidence(
            extraction=extraction,
            question_text=question_text,
            transcript=request.transcript,
            rubric=rubric,
            question_item=question_item,
        )
        verified_count, unverified_count = count_quote_verification(extraction)
        live_mistakes = detect_mistakes(
            extraction=extraction,
            scoring=scoring,
            transcript=request.transcript,
            rubric=rubric,
            language=request.language,
        )

        word_count = len(request.transcript.split())
        duration = (
            request.telemetry.speaking_duration_seconds
            if request.telemetry is not None
            else None
        )
        wpm, pacing_status = _compute_pacing(word_count, duration)
        filler_count, filler_found, filler_ratio = detect_filler_words(
            request.transcript
        )

        verified_star_dims = sum(
            1
            for dim_enum in (
                RubricDimensionName.SITUATION,
                RubricDimensionName.TASK,
                RubricDimensionName.ACTION,
                RubricDimensionName.RESULT,
            )
            if scoring.dimensions[dim_enum].verified_quotes
        )
        delivery_metrics = RealtimeDeliveryMetrics(
            word_count=word_count,
            speaking_duration_seconds=duration,
            words_per_minute=wpm,
            pacing_status=pacing_status,  # type: ignore[arg-type]
            filler_word_count=filler_count,
            filler_words_found=filler_found,
            filler_ratio_percent=filler_ratio,
            star_coverage_ratio=round(verified_star_dims / 4.0, 2),
            response_latency_ms=(
                request.telemetry.response_latency_ms
                if request.telemetry is not None
                else None
            ),
            pause_count=(
                request.telemetry.pause_count
                if request.telemetry is not None
                else None
            ),
        )

        if (
            not request.is_final
            and scoring.overall_status == OverallEvaluationStatus.INSUFFICIENT_EVIDENCE
        ):
            assessment_status = "STREAMING_PARTIAL"
            overall_score: float | None = None
            rubric_score: float | None = None
        else:
            assessment_status = scoring.overall_status.value
            overall_score = scoring.overall_percentage
            rubric_score = scoring.overall_score

        dimension_scores: dict[str, DimensionRealtimeScore] = {}
        for dim_enum, detail in scoring.dimensions.items():
            key = dim_enum.value
            status_val = (
                detail.evidence_status.value
                if detail.evidence_status is not None
                else assessment_status
            )
            dimension_scores[key] = DimensionRealtimeScore(
                dimension=key,
                score_0_to_4=detail.score,
                score_0_to_100=round((detail.score / 4.0) * 100.0, 1),
                status=status_val,
                level_label=detail.level_label,
                verified_quotes=list(detail.verified_quotes),
                rationale=detail.rationale,
            )

        prev_scores = [
            float(turn.overall_score)
            for turn in request.previous_turns
            if turn.overall_score is not None
        ]
        all_scores = list(prev_scores)
        if overall_score is not None:
            all_scores.append(overall_score)

        session_snapshot = RealtimeSessionSnapshot(
            session_turn_count=len(request.previous_turns) + 1,
            scored_turn_count=len(all_scores),
            live_session_average_score=(
                round(sum(all_scores) / len(all_scores), 1) if all_scores else None
            ),
            delta_vs_previous_turn=(
                round(overall_score - prev_scores[-1], 1)
                if overall_score is not None and prev_scores
                else None
            ),
            live_trend=_compute_live_trend(all_scores),
        )

        evaluated_at = datetime.now(timezone.utc)
        return RealtimeAssessmentResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            assessment_status=assessment_status,  # type: ignore[arg-type]
            overall_score=overall_score,
            rubric_score_0_to_4=rubric_score,
            dimension_scores=dimension_scores,
            delivery_metrics=delivery_metrics,
            live_mistakes=live_mistakes,
            suggested_probe=scoring.suggested_probe,
            session_snapshot=session_snapshot,
            data_provenance=RealtimeDataProvenance(
                evaluated_at=evaluated_at,
                captured_at=request.captured_at or evaluated_at,
                is_final=request.is_final,
                records_processed=len(request.previous_turns) + 1,
                verified_quotes_count=verified_count,
                unverified_quotes_discarded=unverified_count,
                grounded_only=True,
            ),
            metadata=FeatureMetadata(
                model=self._llm_client.model_name,
                prompt_version=self._settings.prompt_version,
                rubric_version=rubric.rubric_version,
                extractor_version=self._settings.extractor_version,
            ),
        )
