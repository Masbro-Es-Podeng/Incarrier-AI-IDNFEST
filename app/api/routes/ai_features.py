"""Internal API routes for Review, Summary, Instructor, Tracking, Realtime Assessment, and Learning Path."""

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.api.deps import (
    error_response,
    get_llm_client,
    is_valid_internal_api_key,
    map_llm_error_to_response,
    validate_transcript_length,
    verify_internal_api_key,
)
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.llm.base import (
    LLMClient,
    LLMError,
    LLMMalformedOutputError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.schemas.coaching import (
    InstructorRequest,
    InstructorResponse,
    ReviewRequest,
    ReviewResponse,
    SummaryRequest,
    SummaryResponse,
    TrackingAnalyzeRequest,
    TrackingAnalyzeResponse,
)
from app.schemas.evidence import ErrorDetail, ErrorResponse
from app.schemas.learning_path import (
    LearningPathGenerateRequest,
    LearningPathGenerateResponse,
    LearningPathGradeRequest,
    LearningPathGradeResponse,
    RealtimeAssessmentRequest,
    RealtimeAssessmentResponse,
)
from app.services.coaching_service import CoachingService, analyze_tracking
from app.services.interview_evaluator import QuestionResolutionError
from app.services.learning_path_service import (
    InvalidAnswerKeyTokenError,
    LearningPathService,
)
from app.services.realtime_assessor import RealtimeAssessorService

router = APIRouter(prefix="/internal/ai/v1", tags=["ai-features"])
logger = setup_logging()

_COMMON_ERROR_RESPONSES = {
    401: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def get_coaching_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> CoachingService:
    return CoachingService(llm_client=llm_client, settings=settings)


def get_realtime_assessor_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> RealtimeAssessorService:
    return RealtimeAssessorService(llm_client=llm_client, settings=settings)


def get_learning_path_service(
    settings: Settings = Depends(get_settings),
    llm_client: LLMClient = Depends(get_llm_client),
) -> LearningPathService:
    return LearningPathService(llm_client=llm_client, settings=settings)


def _check_texts_length(
    texts: list[str | None],
    settings: Settings,
    request_id: str | None,
) -> JSONResponse | None:
    for text in texts:
        if text:
            err = validate_transcript_length(
                transcript=text, settings=settings, request_id=request_id
            )
            if err is not None:
                return err
    return None


def _extract_ws_api_key(websocket: WebSocket) -> str:
    provided = websocket.headers.get("X-Internal-API-Key", "").strip()
    if provided:
        return provided
    auth_header = websocket.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return websocket.query_params.get("api_key", "").strip()


def _ws_error_payload(code: str, message: str, request_id: str | None) -> dict:
    return ErrorResponse(
        error=ErrorDetail(code=code, message=message, request_id=request_id)
    ).model_dump()


@router.post(
    "/coaching/review",
    response_model=ReviewResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def coaching_review(
    payload: ReviewRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: CoachingService = Depends(get_coaching_service),
) -> ReviewResponse | JSONResponse:
    """Generate a structured, evidence-grounded Review for an answer or session."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    length_err = _check_texts_length(
        [payload.transcript, *[t.transcript for t in payload.turns]], settings, req_id
    )
    if length_err is not None:
        return length_err
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.review(effective)
    except QuestionResolutionError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), req_id)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Coaching review")


@router.post(
    "/coaching/summary",
    response_model=SummaryResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def coaching_summary(
    payload: SummaryRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: CoachingService = Depends(get_coaching_service),
) -> SummaryResponse | JSONResponse:
    """Generate a grounded Ringkasan (Summary) in brief, detailed, or bullet_points style."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    length_err = _check_texts_length(
        [payload.transcript, *[t.transcript for t in payload.turns]], settings, req_id
    )
    if length_err is not None:
        return length_err
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.summarize(effective)
    except QuestionResolutionError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), req_id)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Coaching summary")


@router.post(
    "/coaching/instructor",
    response_model=InstructorResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def coaching_instructor(
    payload: InstructorRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: CoachingService = Depends(get_coaching_service),
) -> InstructorResponse | JSONResponse:
    """Diagnose answer mistakes and return instructor guidance with an honest template."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    length_err = validate_transcript_length(payload.transcript, settings, req_id)
    if length_err is not None:
        return length_err
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.instruct(effective)
    except QuestionResolutionError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), req_id)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Instructor coaching")


@router.post(
    "/tracking/analyze",
    response_model=TrackingAnalyzeResponse,
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_internal_api_key)],
)
async def tracking_analyze(
    payload: TrackingAnalyzeRequest,
    request: Request,
) -> TrackingAnalyzeResponse:
    """Analyze chronological user progress, mastery levels, and recurring mistakes."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    return analyze_tracking(effective)


@router.post(
    "/assessment/realtime",
    response_model=RealtimeAssessmentResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def assess_realtime(
    payload: RealtimeAssessmentRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: RealtimeAssessorService = Depends(get_realtime_assessor_service),
) -> RealtimeAssessmentResponse | JSONResponse:
    """Evaluate a live interview turn strictly from actual transcript and telemetry."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    length_err = validate_transcript_length(payload.transcript, settings, req_id)
    if length_err is not None:
        return length_err
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.assess(effective)
    except QuestionResolutionError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), req_id)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Realtime assessment")


@router.websocket("/assessment/realtime/ws")
async def assess_realtime_ws(
    websocket: WebSocket,
    settings: Settings = Depends(get_settings),
    service: RealtimeAssessorService = Depends(get_realtime_assessor_service),
) -> None:
    """Stream realtime interview assessments over WebSocket with API-key auth."""
    provided_key = _extract_ws_api_key(websocket)
    if not is_valid_internal_api_key(provided_key, settings):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    await websocket.accept()
    while True:
        try:
            raw_msg = await websocket.receive_json()
        except WebSocketDisconnect:
            break
        except ValueError:
            await websocket.send_json(
                _ws_error_payload("VALIDATION_ERROR", "Invalid JSON message.", None)
            )
            continue

        req_id = raw_msg.get("request_id") if isinstance(raw_msg, dict) else None
        try:
            payload = RealtimeAssessmentRequest.model_validate(raw_msg)
        except ValidationError as exc:
            fields = [
                ".".join(str(part) for part in err.get("loc", []))
                for err in exc.errors()
            ]
            msg = (
                f"Request validation failed for: {', '.join(fields)}."
                if fields
                else "Request validation failed."
            )
            await websocket.send_json(_ws_error_payload("VALIDATION_ERROR", msg, req_id))
            continue

        if len(payload.transcript) > settings.max_transcript_chars:
            await websocket.send_json(
                _ws_error_payload(
                    "VALIDATION_ERROR",
                    f"Transcript exceeds maximum allowed length of {settings.max_transcript_chars} characters.",
                    payload.request_id,
                )
            )
            continue

        try:
            result = await service.assess(payload)
            await websocket.send_json(result.model_dump(mode="json"))
        except QuestionResolutionError as exc:
            await websocket.send_json(
                _ws_error_payload("VALIDATION_ERROR", str(exc), payload.request_id)
            )
        except LLMTimeoutError:
            logger.warning("Realtime WS timed out request_id=%s", payload.request_id)
            await websocket.send_json(
                _ws_error_payload(
                    "LLM_TIMEOUT",
                    "Evidence extraction provider timed out.",
                    payload.request_id,
                )
            )
        except LLMRateLimitError:
            logger.warning("Realtime WS rate limited request_id=%s", payload.request_id)
            await websocket.send_json(
                _ws_error_payload(
                    "LLM_RATE_LIMIT",
                    "Evidence extraction provider rate limit exceeded.",
                    payload.request_id,
                )
            )
        except LLMMalformedOutputError:
            logger.warning("Realtime WS malformed output request_id=%s", payload.request_id)
            await websocket.send_json(
                _ws_error_payload(
                    "LLM_MALFORMED_OUTPUT",
                    "Evidence extraction provider returned invalid structured output.",
                    payload.request_id,
                )
            )
        except LLMError:
            logger.warning("Realtime WS provider error request_id=%s", payload.request_id)
            await websocket.send_json(
                _ws_error_payload(
                    "LLM_PROVIDER_ERROR",
                    "Evidence extraction provider is temporarily unavailable.",
                    payload.request_id,
                )
            )


@router.post(
    "/learning-path/generate",
    response_model=LearningPathGenerateResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def generate_learning_path(
    payload: LearningPathGenerateRequest,
    request: Request,
    service: LearningPathService = Depends(get_learning_path_service),
) -> LearningPathGenerateResponse | JSONResponse:
    """Generate a personalized Learning Path and test items targeting real weaknesses."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.generate(effective)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Learning path generation")


@router.post(
    "/learning-path/grade-test",
    response_model=LearningPathGradeResponse,
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(verify_internal_api_key)],
)
async def grade_learning_path_test(
    payload: LearningPathGradeRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    service: LearningPathService = Depends(get_learning_path_service),
) -> LearningPathGradeResponse | JSONResponse:
    """Grade Learning Path module test answers strictly against actual submissions."""
    req_id = payload.request_id or request.headers.get("X-Request-ID")
    length_err = _check_texts_length(
        [sub.answer_text for sub in payload.submissions], settings, req_id
    )
    if length_err is not None:
        return length_err
    effective = (
        payload.model_copy(update={"request_id": req_id})
        if payload.request_id != req_id
        else payload
    )
    try:
        return await service.grade_test(effective)
    except InvalidAnswerKeyTokenError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), req_id)
    except LLMError as exc:
        return map_llm_error_to_response(exc, request_id=req_id, operation="Learning path test grading")
