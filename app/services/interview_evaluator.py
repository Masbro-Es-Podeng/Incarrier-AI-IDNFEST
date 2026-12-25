"""End-to-end interview evaluation orchestrator service."""

from app.core.config import Settings
from app.llm.base import LLMClient
from app.schemas.evidence import EvidenceExtractRequest, ExtractOptions
from app.schemas.interview import (
    InterviewEvaluateRequest,
    InterviewEvaluateResponse,
    InterviewEvaluationMetadata,
)
from app.services.content_loader import load_rubric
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
        question_text = request.question.strip() if request.question else None
        if not question_text:
            raise QuestionResolutionError(
                "Question text is required; static question_bank lookup has been removed."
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

        rubric = load_rubric(self._settings.rubric_version)
        scoring = score_star_evidence(
            extraction=extraction,
            question_text=question_text,
            transcript=request.transcript,
            rubric=rubric,
            question_item=None,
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
                question_bank_version=None,
                question_version=None,
                extractor_version=self._settings.extractor_version,
                source_modality=request.source_modality,
                transcript_edited=request.transcript_edited,
            ),
        )
