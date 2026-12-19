"""Internal API route for STAR evidence extraction."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.deps import (
    UnauthorizedInternalError,
    get_llm_client,
    map_llm_error_to_response,
    validate_transcript_length,
    verify_internal_api_key,
)
from app.core.config import Settings, get_settings
from app.llm.base import LLMClient, LLMError
from app.schemas.evidence import (
    ErrorResponse,
    EvidenceExtractRequest,
    EvidenceExtractResponse,
)
from app.services.extractor import STARExtractorService

router = APIRouter(prefix="/internal/ai/v1", tags=["evidence"])

__all__ = ["UnauthorizedInternalError", "get_llm_client", "router"]


def get_extractor_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> STARExtractorService:
    """Construct STARExtractorService with active settings and LLM client."""
    return STARExtractorService(llm_client=llm_client, settings=settings)


@router.post(
    "/evidence/extract",
    response_model=EvidenceExtractResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def extract_evidence(
    payload: EvidenceExtractRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: STARExtractorService = Depends(get_extractor_service),
) -> EvidenceExtractResponse | JSONResponse:
    """Extract and validate STAR evidence from a candidate interview transcript."""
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
        return await service.extract(effective_payload)
    except LLMError as exc:
        return map_llm_error_to_response(
            exc, request_id=effective_request_id, operation="Extraction"
        )
