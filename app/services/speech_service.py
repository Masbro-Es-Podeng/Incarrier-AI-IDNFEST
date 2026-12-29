"""Free TTS (edge-tts) and STT (Gemini multimodal / Groq Whisper / OpenAI-compatible) service helpers."""

import asyncio
import base64
import math
import re
from typing import Any, Literal

import httpx

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.provider_client import get_shared_http_client
from app.schemas.speech import STTTranscribeResponse, TTSSynthesizeRequest

logger = setup_logging()

# Minimal valid MP3 frame bytes for mock/test synthesis mode.
_MOCK_MP3_BYTES = b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00"

_SAFE_VOICE_RE = re.compile(r"^[a-zA-Z0-9_-]{3,80}$")

_ALLOWED_AUDIO_MIME_TYPES: frozenset[str] = frozenset(
    {
        "audio/webm",
        "video/webm",
        "audio/ogg",
        "audio/mpeg",
        "audio/mp3",
        "audio/mp4",
        "audio/m4a",
        "audio/x-m4a",
        "audio/wav",
        "audio/x-wav",
        "audio/flac",
    }
)

_MIME_TO_EXT: dict[str, str] = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
}


class SpeechError(Exception):
    """Base controlled error for speech operations."""


class SpeechValidationError(SpeechError):
    """Raised when TTS/STT input fails validation."""


class SpeechPayloadTooLargeError(SpeechError):
    """Raised when uploaded audio exceeds configured byte limit."""


class SpeechNotConfiguredError(SpeechError):
    """Raised when required STT provider API key is missing."""


class SpeechTimeoutError(SpeechError):
    """Raised when an upstream speech provider times out."""


class SpeechRateLimitError(SpeechError):
    """Raised when an upstream speech provider returns HTTP 429."""


class SpeechProviderError(SpeechError):
    """Raised when an upstream speech provider fails unexpectedly."""


def normalize_speech_language(lang: str) -> Literal["id", "en"]:
    """Normalize supported language codes ('id', 'id-ID', 'en', 'en-US') to 'id' | 'en'."""
    cleaned = (lang or "").strip().lower()
    if cleaned in {"id", "id-id"}:
        return "id"
    if cleaned in {"en", "en-us"}:
        return "en"
    raise SpeechValidationError(
        "Unsupported language. Use 'id', 'id-ID', 'en', or 'en-US'."
    )


def format_edge_rate(rate: float) -> str:
    """Convert numeric playback rate (0.5..2.0) to edge-tts percentage string."""
    pct = round((rate - 1.0) * 100)
    return f"{pct:+d}%"


def _normalize_mime_type(content_type: str | None) -> str:
    raw = (content_type or "").split(";", 1)[0].strip().lower()
    return raw


def _safe_filename(filename: str | None, normalized_mime: str) -> str:
    ext = _MIME_TO_EXT.get(normalized_mime, "webm")
    if not filename:
        return f"audio.{ext}"
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", filename.strip())
    if not cleaned or cleaned in {".", ".."}:
        return f"audio.{ext}"
    return cleaned[:100]


def _resolve_stt_api_key(settings: Settings, provider: str) -> str:
    key = settings.stt_api_key.get_secret_value().strip()
    if not key and settings.llm_provider.strip().lower() == provider:
        key = settings.llm_api_key.get_secret_value().strip()
    if not key or key.lower() == "replace_me":
        raise SpeechNotConfiguredError(
            f"STT provider API key is not configured for '{provider}'. "
            f"Set STT_API_KEY (or LLM_API_KEY when LLM_PROVIDER={provider})."
        )
    return key


async def _transcribe_with_gemini(
    audio_bytes: bytes,
    normalized_mime: str,
    norm_lang: Literal["id", "en"],
    settings: Settings,
) -> STTTranscribeResponse:
    api_key = _resolve_stt_api_key(settings, "gemini")
    base_url = (
        settings.stt_base_url.strip().rstrip("/")
        or "https://generativelanguage.googleapis.com/v1beta"
    )
    model = settings.stt_model.strip() or "gemini-3.1-flash-lite"
    gemini_mime = "audio/webm" if normalized_mime == "video/webm" else normalized_mime

    if norm_lang == "id":
        prompt = (
            "Transkripsikan rekaman audio ini secara verbatim ke dalam Bahasa Indonesia "
            "(pertahankan istilah teknis/Inggris apa adanya bila diucapkan). "
            "Kembalikan HANYA teks transkrip tanpa catatan, tanda kutip, atau penjelasan tambahan."
        )
    else:
        prompt = (
            "Transcribe this audio recording verbatim in English. "
            "Return ONLY the transcript text with no notes, quotes, or extra commentary."
        )

    endpoint = f"{base_url}/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": gemini_mime,
                            "data": base64.b64encode(audio_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }

    client = get_shared_http_client(settings.stt_timeout_seconds)
    try:
        response = await client.post(
            endpoint,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
        )
    except httpx.TimeoutException as exc:
        logger.warning("Gemini STT request timed out")
        raise SpeechTimeoutError("STT provider timed out.") from exc
    except httpx.HTTPError as exc:
        logger.warning("Gemini STT HTTP error error=%s", type(exc).__name__)
        raise SpeechProviderError("STT provider is temporarily unavailable.") from exc

    if response.status_code == 429:
        logger.warning("Gemini STT rate limited")
        raise SpeechRateLimitError("STT provider rate limit exceeded.")
    if response.status_code >= 400:
        logger.warning("Gemini STT provider error status=%d", response.status_code)
        raise SpeechProviderError("STT provider returned an error.")

    try:
        data = response.json()
    except ValueError as exc:
        raise SpeechProviderError("STT provider returned invalid JSON.") from exc

    candidates = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise SpeechProviderError("STT provider response missing candidates.")

    content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        raise SpeechProviderError("STT provider response missing transcript parts.")

    text_chunks = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    transcript = " ".join(chunk.strip() for chunk in text_chunks if chunk.strip()).strip()
    if not transcript:
        raise SpeechProviderError("STT provider returned empty transcript.")

    return STTTranscribeResponse(
        transcript=transcript,
        language=norm_lang,
        provider="gemini",
        model=model,
        duration_seconds=None,
        confidence=None,
    )


def _extract_confidence(payload: dict[str, Any]) -> float | None:
    segments = payload.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    probs: list[float] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        avg_logprob = seg.get("avg_logprob")
        if isinstance(avg_logprob, (int, float)) and math.isfinite(avg_logprob):
            prob = math.exp(min(0.0, float(avg_logprob)))
            probs.append(max(0.0, min(1.0, prob)))
    if not probs:
        return None
    return round(sum(probs) / len(probs), 4)


async def _collect_edge_tts_bytes(text: str, voice: str, rate_str: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            data = chunk.get("data")
            if isinstance(data, (bytes, bytearray)) and data:
                chunks.append(bytes(data))
    return b"".join(chunks)


async def synthesize_speech(
    payload: TTSSynthesizeRequest,
    settings: Settings,
) -> tuple[bytes, str, str]:
    """Synthesize speech MP3 bytes in memory without persisting audio to disk.

    Returns (audio_bytes, provider_name, voice_name).
    """
    if len(payload.text) > settings.tts_max_chars:
        raise SpeechValidationError(
            f"Text exceeds maximum allowed length of {settings.tts_max_chars} characters."
        )

    norm_lang = normalize_speech_language(payload.language)
    if payload.voice is not None:
        voice = payload.voice.strip()
        if not _SAFE_VOICE_RE.match(voice):
            raise SpeechValidationError("Invalid voice identifier.")
    else:
        voice = (
            settings.tts_voice_id if norm_lang == "id" else settings.tts_voice_en
        ).strip()

    provider = settings.tts_provider.strip().lower()
    if provider == "mock":
        return _MOCK_MP3_BYTES, "mock", voice

    if provider != "edge":
        raise SpeechValidationError(f"Unsupported TTS_PROVIDER: '{settings.tts_provider}'.")

    rate_str = format_edge_rate(payload.rate)
    try:
        audio_bytes = await asyncio.wait_for(
            _collect_edge_tts_bytes(payload.text, voice, rate_str),
            timeout=settings.tts_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        logger.warning("edge-tts synthesis timed out lang=%s", norm_lang)
        raise SpeechTimeoutError("TTS provider timed out.") from exc
    except Exception as exc:
        logger.warning("edge-tts synthesis failed lang=%s error=%s", norm_lang, type(exc).__name__)
        raise SpeechProviderError("TTS provider is temporarily unavailable.") from exc

    if not audio_bytes:
        raise SpeechProviderError("TTS provider returned empty audio.")

    return audio_bytes, "edge", voice


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    language: str,
    settings: Settings,
) -> STTTranscribeResponse:
    """Transcribe in-memory audio bytes via mock or Groq/OpenAI-compatible Whisper API.

    Never stores audio on disk and never logs raw audio or transcript text.
    """
    norm_lang = normalize_speech_language(language)

    if len(audio_bytes) == 0:
        raise SpeechValidationError("Audio file must not be empty.")
    if len(audio_bytes) > settings.stt_max_audio_bytes:
        raise SpeechPayloadTooLargeError(
            f"Audio file exceeds maximum allowed size of {settings.stt_max_audio_bytes} bytes."
        )

    normalized_mime = _normalize_mime_type(content_type)
    if normalized_mime not in _ALLOWED_AUDIO_MIME_TYPES:
        raise SpeechValidationError(
            f"Unsupported audio content type: '{normalized_mime or 'unknown'}'."
        )

    provider = settings.stt_provider.strip().lower()
    if provider == "mock":
        return STTTranscribeResponse(
            transcript="Mock transcribed answer.",
            language=norm_lang,
            provider="mock",
            model="mock-stt",
            duration_seconds=1.0,
            confidence=0.95,
        )

    if provider == "gemini":
        return await _transcribe_with_gemini(
            audio_bytes=audio_bytes,
            normalized_mime=normalized_mime,
            norm_lang=norm_lang,
            settings=settings,
        )

    if provider not in {"groq", "openai_compatible"}:
        raise SpeechValidationError(f"Unsupported STT_PROVIDER: '{settings.stt_provider}'.")

    api_key = _resolve_stt_api_key(settings, provider)
    base_url = settings.stt_base_url.strip().rstrip("/") or "https://api.groq.com/openai/v1"
    endpoint = f"{base_url}/audio/transcriptions"

    client = get_shared_http_client(settings.stt_timeout_seconds)
    safe_name = _safe_filename(filename, normalized_mime)

    try:
        response = await client.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (safe_name, audio_bytes, normalized_mime)},
            data={
                "model": settings.stt_model,
                "language": norm_lang,
                "response_format": "verbose_json",
            },
        )
    except httpx.TimeoutException as exc:
        logger.warning("STT request timed out provider=%s", provider)
        raise SpeechTimeoutError("STT provider timed out.") from exc
    except httpx.HTTPError as exc:
        logger.warning("STT HTTP error provider=%s error=%s", provider, type(exc).__name__)
        raise SpeechProviderError("STT provider is temporarily unavailable.") from exc

    if response.status_code == 429:
        logger.warning("STT rate limited provider=%s", provider)
        raise SpeechRateLimitError("STT provider rate limit exceeded.")
    if response.status_code >= 400:
        logger.warning("STT provider error status=%d provider=%s", response.status_code, provider)
        raise SpeechProviderError("STT provider returned an error.")

    try:
        data = response.json()
    except ValueError as exc:
        raise SpeechProviderError("STT provider returned invalid JSON.") from exc

    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise SpeechProviderError("STT provider response missing transcript text.")

    duration_raw = data.get("duration")
    duration = (
        round(float(duration_raw), 3)
        if isinstance(duration_raw, (int, float)) and math.isfinite(duration_raw)
        else None
    )

    return STTTranscribeResponse(
        transcript=data["text"].strip(),
        language=norm_lang,
        provider=provider,
        model=settings.stt_model,
        duration_seconds=duration,
        confidence=_extract_confidence(data),
    )
