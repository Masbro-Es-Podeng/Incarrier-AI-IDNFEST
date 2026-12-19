"""End-to-end interview evaluation orchestrator service."""

from app.core.config import Settings
from app.llm.base import LLMClient
from app.schemas.evidence import EvidenceExtractRequest, ExtractOptions
from app.schemas.interview import (
    InterviewEvaluateRequest,
    InterviewEvaluateResponse,
    InterviewEvaluationMetadata,
)
from app.services.content_loader import find_question, load_rubric
from app.services.extractor import STARExtractorService
from app.services.feedback_writer import FeedbackWriterService
from app.services.scorer import score_star_evidence


class QuestionResolutionError(ValueError):
    """Raised when question text cannot be resolved from request or question bank."""


class InterviewEvaluatorService:
    """Runs STAR extraction, quote validation, deterministic scoring, and feedback."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._extractor = STARExtractorService(llm_client=llm_client, settings=settings)
        self._feedback_writer = FeedbackWriterService(
            llm_client=llm_client, settings=settings
        )

    async def evaluate(
        self, request: InterviewEvaluateRequest
    ) -> InterviewEvaluateResponse:
        """Execute full STAR interview evaluation pipeline for one turn."""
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

        extract_request = EvidenceExtractRequest(
            request_id=request.request_id,
            question_id=request.question_id,
            question=question_text,
            language=request.language,
            transcript=request.transcript,
            options=ExtractOptions(include_summary=request.options.include_summary),
        )
        extraction = await self._extractor.extract(extract_request)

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

        feedback = None
        if request.options.include_feedback:
            feedback = await self._feedback_writer.write_feedback(
                question=question_text,
                extraction=extraction,
                scoring=scoring,
                request_id=request.request_id,
            )

        return InterviewEvaluateResponse(
            request_id=request.request_id,
            turn_id=request.turn_id,
            question_id=request.question_id,
            status=extraction.status,
            evidence=extraction,
            scoring=scoring,
            feedback=feedback,
            metadata=InterviewEvaluationMetadata(
                model=self._llm_client.model_name,
                prompt_version=self._settings.prompt_version,
                feedback_prompt_version=self._settings.feedback_prompt_version,
                rubric_version=rubric.rubric_version,
                question_bank_version=self._settings.question_bank_version,
                question_version=(
                    question_item.version if question_item is not None else None
                ),
                extractor_version=self._settings.extractor_version,
                source_modality=request.source_modality,
                transcript_edited=request.transcript_edited,
            ),
        )
