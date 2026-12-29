"""FastAPI application entrypoint for INKARIER STAR Evidence Extractor."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.deps import UnauthorizedInternalError
from app.api.routes.ai_features import router as ai_features_router
from app.api.routes.evidence import router as evidence_router
from app.api.routes.hono_v1 import router as hono_v1_router
from app.api.routes.interview import router as interview_router
from app.api.routes.speech import router as speech_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.llm.provider_client import close_shared_http_clients
from app.schemas.evidence import ErrorDetail, ErrorResponse, HealthResponse


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """Manage shared HTTP connection pool lifecycle across app startup and shutdown."""
    yield
    await close_shared_http_clients()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    logger = setup_logging(settings.log_level)

    application = FastAPI(
        title="INKARIER STAR Evidence Extractor",
        version=settings.extractor_version,
        description="Internal AI service for structured STAR evidence extraction.",
        lifespan=_lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return consistent 422 error payload without echoing raw transcript content."""
        fields = [
            ".".join(str(part) for part in err.get("loc", []))
            for err in exc.errors()
        ]
        detail_msg = "Request validation failed."
        if fields:
            detail_msg = f"Request validation failed for: {', '.join(fields)}."

        payload = ErrorResponse(
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message=detail_msg,
                request_id=request.headers.get("X-Request-ID"),
            )
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Return safe 500 error without stack traces or secrets."""
        logger.error("Unhandled internal error on %s", request.url.path)
        payload = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                request_id=request.headers.get("X-Request-ID"),
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @application.exception_handler(UnauthorizedInternalError)
    async def unauthorized_exception_handler(
        request: Request, exc: UnauthorizedInternalError
    ) -> JSONResponse:
        """Return consistent 401 payload when internal API key verification fails."""
        payload = ErrorResponse(
            error=ErrorDetail(
                code="UNAUTHORIZED",
                message="Invalid or missing internal API key.",
                request_id=request.headers.get("X-Request-ID"),
            )
        )
        return JSONResponse(status_code=401, content=payload.model_dump())

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        """Return service liveness status."""
        return HealthResponse(status="ok", service=settings.app_name)

    application.include_router(evidence_router)
    application.include_router(interview_router)
    application.include_router(ai_features_router)
    application.include_router(hono_v1_router)
    application.include_router(speech_router)

    return application


app = create_app()
