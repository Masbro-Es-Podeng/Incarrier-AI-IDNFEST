"""Shared FastAPI dependencies and consistent HTTP error responses."""

import hmac

from fastapi import Depends, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import (
    APIKeyHeader,
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.llm.base import (
    LLMClient,
    LLMError,
    LLMMalformedOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.provider_client import create_llm_client
from app.schemas.evidence import ErrorDetail, ErrorResponse

logger = setup_logging()

_api_key_header = APIKeyHeader(name="X-Internal-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


class UnauthorizedInternalError(Exception):
    """Raised when X-Internal-API-Key header fails verification."""


_PRODUCTION_ENVS = {"production", "prod", "staging"}


def is_valid_internal_api_key(provided_key: str | None, settings: Settings) -> bool:
    """Return True when provided_key matches INTERNAL_API_KEY.

    Fail-closed in production/staging if INTERNAL_API_KEY is unset.
    """
    expected_key = settings.internal_api_key.get_secret_value().strip()
    if not expected_key:
        if settings.app_env.strip().lower() in _PRODUCTION_ENVS:
            return False
        return True
    cleaned = (provided_key or "").strip()
    return bool(cleaned) and hmac.compare_digest(cleaned, expected_key)


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Resolve the configured LLMClient instance."""
    return create_llm_client(settings)


def verify_internal_api_key(
    api_key_header: str | None = Security(_api_key_header),
    bearer_credentials: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce X-Internal-API-Key or Authorization Bearer token when INTERNAL_API_KEY is configured."""
    provided_key = (api_key_header or "").strip()
    if not provided_key and bearer_credentials is not None:
        if bearer_credentials.scheme.lower() == "bearer":
            provided_key = bearer_credentials.credentials.strip()

    if not is_valid_internal_api_key(provided_key, settings):
        raise UnauthorizedInternalError("Invalid internal API key.")


def error_response(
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


def validate_transcript_length(
    transcript: str,
    settings: Settings,
    request_id: str | None,
) -> JSONResponse | None:
    """Return a 422 JSONResponse if transcript exceeds configured character limit."""
    if len(transcript) <= settings.max_transcript_chars:
        return None
    return error_response(
        status_code=422,
        code="VALIDATION_ERROR",
        message=(
            f"Transcript exceeds maximum allowed length of "
            f"{settings.max_transcript_chars} characters."
        ),
        request_id=request_id,
    )


def map_llm_error_to_response(
    exc: LLMError,
    request_id: str | None,
    operation: str = "Processing",
) -> JSONResponse:
    """Map controlled LLM exceptions to consistent 502/503 HTTP responses."""
    if isinstance(exc, LLMTimeoutError):
        logger.warning("%s timed out request_id=%s", operation, request_id)
        return error_response(
            status_code=503,
            code="LLM_TIMEOUT",
            message="Evidence extraction provider timed out.",
            request_id=request_id,
        )
    if isinstance(exc, LLMRateLimitError):
        logger.warning("%s rate limited request_id=%s", operation, request_id)
        return error_response(
            status_code=503,
            code="LLM_RATE_LIMIT",
            message="Evidence extraction provider rate limit exceeded.",
            request_id=request_id,
        )
    if isinstance(exc, LLMMalformedOutputError):
        logger.warning("%s malformed output request_id=%s", operation, request_id)
        return error_response(
            status_code=502,
            code="LLM_MALFORMED_OUTPUT",
            message="Evidence extraction provider returned invalid structured output.",
            request_id=request_id,
        )
    if isinstance(exc, LLMProviderError):
        logger.warning("%s provider error request_id=%s", operation, request_id)
    return error_response(
        status_code=502,
        code="LLM_PROVIDER_ERROR",
        message="Evidence extraction provider is temporarily unavailable.",
        request_id=request_id,
    )
