"""Internal /internal/v1 API routes matching Incarier-Be-IDNFEST (Hono.js) contracts."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.deps import (
    get_llm_client,
    map_llm_error_to_response,
    validate_transcript_length,
    verify_internal_api_key,
)
from app.core.config import Settings, get_settings
from app.llm.base import LLMClient, LLMError
from app.schemas.evidence import ErrorResponse
from app.schemas.hono_contract import (
    HonoEvidenceExtractionRequest,
    HonoEvidenceExtractionResponse,
    HonoNextQuestionRequest,
    HonoNextQuestionResponse,
    HonoSessionReportRequest,
    HonoSessionReportResponse,
)
from app.services.hono_adapter import HonoIntegrationService

router = APIRouter(prefix="/internal/v1", tags=["hono-v1"])


def get_hono_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> HonoIntegrationService:
    """Construct HonoIntegrationService with active settings and LLM client."""
    return HonoIntegrationService(llm_client=llm_client, settings=settings)


@router.post(
    "/evidence-extractions",
    response_model=HonoEvidenceExtractionResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def extract_evidence_v1(
    payload: HonoEvidenceExtractionRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: HonoIntegrationService = Depends(get_hono_service),
) -> HonoEvidenceExtractionResponse | JSONResponse:
    """Extract and score STAR evidence using the Hono.js /internal/v1 contract."""
    effective_request_id = payload.request_id or request.headers.get("X-Request-Id")
    length_error = validate_transcript_length(
        transcript=payload.transcript,
        settings=settings,
        request_id=effective_request_id,
    )
    if length_error is not None:
        return length_error

    try:
        return await service.extract_evidence(payload)
    except LLMError as exc:
        return map_llm_error_to_response(
            exc, request_id=effective_request_id, operation="Hono evidence extraction"
        )


@router.post(
    "/interview/next-question",
    response_model=HonoNextQuestionResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def generate_next_question_v1(
    payload: HonoNextQuestionRequest,
    request: Request,
    service: HonoIntegrationService = Depends(get_hono_service),
) -> HonoNextQuestionResponse | JSONResponse:
    """Generate a single adaptive interview question using the Hono.js contract."""
    effective_request_id = payload.request_id or request.headers.get("X-Request-Id")
    idempotency_key = request.headers.get("Idempotency-Key")

    try:
        return await service.generate_next_question(
            payload, idempotency_key=idempotency_key
        )
    except LLMError as exc:
        return map_llm_error_to_response(
            exc, request_id=effective_request_id, operation="Adaptive next-question"
        )


@router.post(
    "/interview/reports",
    response_model=HonoSessionReportResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def generate_session_report_v1(
    payload: HonoSessionReportRequest,
    request: Request,
    service: HonoIntegrationService = Depends(get_hono_service),
) -> HonoSessionReportResponse | JSONResponse:
    """Generate a session-level interview report using the Hono.js contract."""
    effective_request_id = payload.request_id or request.headers.get("X-Request-Id")
    try:
        return await service.generate_session_report(payload)
    except LLMError as exc:
        return map_llm_error_to_response(
            exc, request_id=effective_request_id, operation="Session report generation"
        )
