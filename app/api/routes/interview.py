"""Internal API route for full STAR interview evaluation (extract + score + probe + feedback)."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.deps import (
    error_response,
    get_llm_client,
    map_llm_error_to_response,
    validate_transcript_length,
    verify_internal_api_key,
)
from app.core.config import Settings, get_settings
from app.llm.base import LLMClient, LLMError
from app.schemas.evidence import ErrorResponse
from app.schemas.interview import (
    InterviewEvaluateRequest,
    InterviewEvaluateResponse,
)
from app.services.interview_evaluator import (
    InterviewEvaluatorService,
    QuestionResolutionError,
)

router = APIRouter(prefix="/internal/ai/v1", tags=["interview"])


def get_interview_evaluator_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> InterviewEvaluatorService:
    """Construct InterviewEvaluatorService with active settings and LLM client."""
    return InterviewEvaluatorService(llm_client=llm_client, settings=settings)


@router.post(
    "/interview/evaluate",
    response_model=InterviewEvaluateResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def evaluate_interview_answer(
    payload: InterviewEvaluateRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: InterviewEvaluatorService = Depends(get_interview_evaluator_service),
) -> InterviewEvaluateResponse | JSONResponse:
    """Run full STAR extraction, deterministic scoring, probe selection, and feedback."""
    effective_request_id = payload.request_id or request.headers.get("X-Request-ID")

    length_error = validate_transcript_length(
        transcript=payload.transcript,
        settings=settings,
        request_id=effective_request_id,
    )
    if length_error is not None:
        return length_error

    effective_payload = (
        payload.model_copy(update={"request_id": effective_request_id})
        if payload.request_id != effective_request_id
        else payload
    )

    try:
        return await service.evaluate(effective_payload)
    except QuestionResolutionError as exc:
        return error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=str(exc),
            request_id=effective_request_id,
        )
    except LLMError as exc:
        return map_llm_error_to_response(
            exc, request_id=effective_request_id, operation="Interview evaluation"
        )
