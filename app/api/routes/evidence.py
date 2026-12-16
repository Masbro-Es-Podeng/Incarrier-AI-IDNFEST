"""Internal API route for STAR evidence extraction."""

import hmac

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.llm.base import (
    LLMClient,
    LLMMalformedOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.provider_client import create_llm_client
from app.schemas.evidence import (
    ErrorDetail,
    ErrorResponse,
    EvidenceExtractRequest,
    EvidenceExtractResponse,
)
from app.services.extractor import STARExtractorService

logger = setup_logging()

router = APIRouter(prefix="/internal/ai/v1", tags=["evidence"])


class UnauthorizedInternalError(Exception):
    """Raised when X-Internal-API-Key header fails verification."""


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Resolve the configured LLMClient instance."""
    return create_llm_client(settings)


def get_extractor_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> STARExtractorService:
    """Construct STARExtractorService with active settings and LLM client."""
    return STARExtractorService(llm_client=llm_client, settings=settings)


def verify_internal_api_key(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce X-Internal-API-Key when INTERNAL_API_KEY is configured."""
    expected_key = settings.internal_api_key.get_secret_value().strip()
    if not expected_key:
        return

    provided_key = request.headers.get("X-Internal-API-Key", "")
    if not hmac.compare_digest(provided_key, expected_key):
        raise UnauthorizedInternalError("Invalid internal API key.")


def _error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str | None,
) -> JSONResponse:
    """Build a consistent ErrorResponse JSON payload."""
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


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

    if len(payload.transcript) > settings.max_transcript_chars:
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message=(
                f"Transcript exceeds maximum allowed length of "
                f"{settings.max_transcript_chars} characters."
            ),
            request_id=effective_request_id,
        )

    effective_payload = (
        payload.model_copy(update={"request_id": effective_request_id})
        if payload.request_id != effective_request_id
        else payload
    )

    try:
        return await service.extract(effective_payload)
    except LLMTimeoutError:
        logger.warning("Extraction timed out request_id=%s", effective_request_id)
        return _error_response(
            status_code=503,
            code="LLM_TIMEOUT",
            message="Evidence extraction provider timed out.",
            request_id=effective_request_id,
        )
    except LLMRateLimitError:
        logger.warning("Extraction rate limited request_id=%s", effective_request_id)
        return _error_response(
            status_code=503,
            code="LLM_RATE_LIMIT",
            message="Evidence extraction provider rate limit exceeded.",
            request_id=effective_request_id,
        )
    except LLMMalformedOutputError:
        logger.warning(
            "Extraction malformed output request_id=%s", effective_request_id
        )
        return _error_response(
            status_code=502,
            code="LLM_MALFORMED_OUTPUT",
            message="Evidence extraction provider returned invalid structured output.",
            request_id=effective_request_id,
        )
    except LLMProviderError:
        logger.warning("Extraction provider error request_id=%s", effective_request_id)
        return _error_response(
            status_code=502,
            code="LLM_PROVIDER_ERROR",
            message="Evidence extraction provider is temporarily unavailable.",
            request_id=effective_request_id,
        )
