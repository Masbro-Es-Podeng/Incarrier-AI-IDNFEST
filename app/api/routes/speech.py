"""Internal /internal/ai/v1/speech routes for free TTS (edge-tts) and STT (Groq Whisper)."""

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from app.api.deps import error_response, verify_internal_api_key
from app.core.config import Settings, get_settings
from app.schemas.evidence import ErrorResponse
from app.schemas.speech import STTTranscribeResponse, TTSSynthesizeRequest
from app.services.speech_service import (
    SpeechNotConfiguredError,
    SpeechPayloadTooLargeError,
    SpeechProviderError,
    SpeechRateLimitError,
    SpeechTimeoutError,
    SpeechValidationError,
    synthesize_speech,
    transcribe_audio,
)

router = APIRouter(
    prefix="/internal/ai/v1/speech",
    tags=["speech"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post(
    "/tts",
    responses={
        200: {"content": {"audio/mpeg": {}}},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def synthesize_tts(
    payload: TTSSynthesizeRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Response:
    """Synthesize speech into MP3 bytes using free edge-tts (or mock)."""
    request_id = request.headers.get("X-Request-Id") or request.headers.get("X-Request-ID")
    try:
        audio_bytes, provider, voice = await synthesize_speech(payload, settings)
    except SpeechValidationError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), request_id)
    except SpeechTimeoutError as exc:
        return error_response(503, "TTS_TIMEOUT", str(exc), request_id)
    except SpeechProviderError as exc:
        return error_response(502, "TTS_PROVIDER_ERROR", str(exc), request_id)

    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store",
            "X-TTS-Provider": provider,
            "X-TTS-Voice": voice,
        },
    )


@router.post(
    "/stt",
    response_model=STTTranscribeResponse,
    responses={
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def transcribe_stt(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("id-ID"),
    settings: Settings = Depends(get_settings),
) -> STTTranscribeResponse | JSONResponse:
    """Transcribe uploaded audio into text via Groq Whisper (or mock) without storing audio."""
    request_id = request.headers.get("X-Request-Id") or request.headers.get("X-Request-ID")
    max_bytes = settings.stt_max_audio_bytes
    audio_bytes = await file.read(max_bytes + 1)

    if len(audio_bytes) > max_bytes:
        return error_response(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Audio file exceeds maximum allowed size of {max_bytes} bytes.",
            request_id,
        )

    try:
        return await transcribe_audio(
            audio_bytes=audio_bytes,
            filename=file.filename,
            content_type=file.content_type,
            language=language,
            settings=settings,
        )
    except SpeechValidationError as exc:
        return error_response(422, "VALIDATION_ERROR", str(exc), request_id)
    except SpeechPayloadTooLargeError as exc:
        return error_response(413, "PAYLOAD_TOO_LARGE", str(exc), request_id)
    except SpeechNotConfiguredError as exc:
        return error_response(503, "STT_NOT_CONFIGURED", str(exc), request_id)
    except SpeechTimeoutError as exc:
        return error_response(503, "STT_TIMEOUT", str(exc), request_id)
    except SpeechRateLimitError as exc:
        return error_response(503, "STT_RATE_LIMIT", str(exc), request_id)
    except SpeechProviderError as exc:
        return error_response(502, "STT_PROVIDER_ERROR", str(exc), request_id)
