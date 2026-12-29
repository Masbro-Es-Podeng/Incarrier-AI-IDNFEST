"""Tests for internal TTS (/internal/ai/v1/speech/tts) and STT (/internal/ai/v1/speech/stt) endpoints."""

import asyncio
import math
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app


def _override_settings(**overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "internal_api_key": "",
        "tts_provider": "mock",
        "stt_provider": "mock",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _with_settings(settings: Settings):
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_tts_mock_returns_mp3():
    client = _with_settings(_override_settings(tts_provider="mock"))
    try:
        res = client.post(
            "/internal/ai/v1/speech/tts",
            json={"text": "Halo, ceritakan pengalaman kerja tim kamu.", "language": "id-ID", "rate": 1.1},
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("audio/mpeg")
        assert res.headers["x-tts-provider"] == "mock"
        assert res.headers["x-tts-voice"] == "id-ID-GadisNeural"
        assert res.headers["cache-control"] == "no-store"
        assert len(res.content) > 0
    finally:
        app.dependency_overrides.clear()


def test_tts_enforces_internal_api_key():
    client = _with_settings(_override_settings(internal_api_key="secret-123"))
    try:
        res = client.post("/internal/ai/v1/speech/tts", json={"text": "Halo", "language": "id-ID"})
        assert res.status_code == 401

        res_ok = client.post(
            "/internal/ai/v1/speech/tts",
            headers={"X-Internal-API-Key": "secret-123"},
            json={"text": "Hello", "language": "en-US"},
        )
        assert res_ok.status_code == 200
        assert res_ok.headers["x-tts-voice"] == "en-US-JennyNeural"
    finally:
        app.dependency_overrides.clear()


def test_tts_validation_errors():
    client = _with_settings(_override_settings(tts_max_chars=10))
    try:
        res_blank = client.post("/internal/ai/v1/speech/tts", json={"text": "   ", "language": "id-ID"})
        assert res_blank.status_code == 422

        res_long = client.post("/internal/ai/v1/speech/tts", json={"text": "a" * 11, "language": "id-ID"})
        assert res_long.status_code == 422

        res_voice = client.post(
            "/internal/ai/v1/speech/tts",
            json={"text": "Halo", "language": "id-ID", "voice": "../bad voice!"},
        )
        assert res_voice.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_tts_edge_success_and_timeout():
    client = _with_settings(_override_settings(tts_provider="edge", tts_timeout_seconds=1.0))
    try:
        with patch(
            "app.services.speech_service._collect_edge_tts_bytes",
            new=AsyncMock(return_value=b"\xff\xfb\x90\x00FAKE_MP3"),
        ):
            res = client.post(
                "/internal/ai/v1/speech/tts",
                json={"text": "Tes suara edge.", "language": "id-ID", "rate": 0.9},
            )
            assert res.status_code == 200
            assert res.headers["x-tts-provider"] == "edge"
            assert res.content == b"\xff\xfb\x90\x00FAKE_MP3"

        with patch(
            "app.services.speech_service._collect_edge_tts_bytes",
            new=AsyncMock(side_effect=asyncio.TimeoutError),
        ):
            res_timeout = client.post(
                "/internal/ai/v1/speech/tts",
                json={"text": "Tes timeout.", "language": "id-ID"},
            )
            assert res_timeout.status_code == 503
            assert res_timeout.json()["error"]["code"] == "TTS_TIMEOUT"
    finally:
        app.dependency_overrides.clear()


def test_stt_mock_returns_transcript():
    client = _with_settings(_override_settings(stt_provider="mock"))
    try:
        res = client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("answer.webm", b"fake-audio-bytes", "audio/webm;codecs=opus")},
            data={"language": "id-ID"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["transcript"] == "Mock transcribed answer."
        assert body["language"] == "id"
        assert body["provider"] == "mock"
        assert body["model"] == "mock-stt"
    finally:
        app.dependency_overrides.clear()


def test_stt_validation_and_size_limit():
    client = _with_settings(_override_settings(stt_provider="mock", stt_max_audio_bytes=10))
    try:
        res_empty = client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("empty.webm", b"", "audio/webm")},
            data={"language": "id-ID"},
        )
        assert res_empty.status_code == 422

        res_mime = client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"language": "id-ID"},
        )
        assert res_mime.status_code == 422

        res_big = client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("big.webm", b"0" * 11, "audio/webm")},
            data={"language": "id-ID"},
        )
        assert res_big.status_code == 413
        assert res_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    finally:
        app.dependency_overrides.clear()


def test_stt_enforces_internal_api_key_and_missing_groq_key():
    client = _with_settings(
        _override_settings(
            internal_api_key="internal-secret",
            stt_provider="groq",
            stt_api_key="",
            llm_provider="mock",
        )
    )
    try:
        res_unauth = client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("a.webm", b"abc", "audio/webm")},
            data={"language": "id-ID"},
        )
        assert res_unauth.status_code == 401

        res_no_key = client.post(
            "/internal/ai/v1/speech/stt",
            headers={"X-Internal-API-Key": "internal-secret"},
            files={"file": ("a.webm", b"abc", "audio/webm")},
            data={"language": "id-ID"},
        )
        assert res_no_key.status_code == 503
        assert res_no_key.json()["error"]["code"] == "STT_NOT_CONFIGURED"
    finally:
        app.dependency_overrides.clear()


def test_stt_groq_multipart_and_rate_limit():
    settings = _override_settings(
        stt_provider="groq",
        stt_model="whisper-large-v3-turbo",
        stt_api_key="gsk-test-key",
        stt_base_url="https://api.groq.com/openai/v1",
    )
    client = _with_settings(settings)
    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "text": " Saya pernah memimpin tim proyek kampus. ",
                "duration": 4.2,
                "segments": [{"avg_logprob": -0.2}],
            },
        )

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        with patch("app.services.speech_service.get_shared_http_client", return_value=mock_http_client):
            res = client.post(
                "/internal/ai/v1/speech/stt",
                files={"file": ("answer.webm", b"audio-data", "audio/webm")},
                data={"language": "id-ID"},
            )
        assert res.status_code == 200
        assert captured["auth"] == "Bearer gsk-test-key"
        assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
        body = res.json()
        assert body["transcript"] == "Saya pernah memimpin tim proyek kampus."
        assert body["provider"] == "groq"
        assert body["duration_seconds"] == 4.2
        assert body["confidence"] == round(math.exp(-0.2), 4)

        rate_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(429, json={"error": "rate limit"}))
        )
        with patch("app.services.speech_service.get_shared_http_client", return_value=rate_client):
            res_429 = client.post(
                "/internal/ai/v1/speech/stt",
                files={"file": ("answer.webm", b"audio-data", "audio/webm")},
                data={"language": "id-ID"},
            )
        assert res_429.status_code == 503
        assert res_429.json()["error"]["code"] == "STT_RATE_LIMIT"
    finally:
        asyncio.run(mock_http_client.aclose())
        app.dependency_overrides.clear()


def test_stt_gemini_fallback_key_and_errors():
    settings = _override_settings(
        llm_provider="gemini",
        llm_api_key="gemini-shared-test-key",
        stt_provider="gemini",
        stt_model="gemini-2.5-flash",
        stt_api_key="",
        stt_base_url="",
    )
    client = _with_settings(settings)
    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": " Saya mengembangkan API FastAPI untuk proyek tim. "}]
                        }
                    }
                ]
            },
        )

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        with patch("app.services.speech_service.get_shared_http_client", return_value=mock_http_client):
            res = client.post(
                "/internal/ai/v1/speech/stt",
                files={"file": ("answer.webm", b"fake-webm-bytes", "video/webm;codecs=vp8")},
                data={"language": "id-ID"},
            )
        assert res.status_code == 200
        assert (
            captured["url"]
            == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        )
        assert captured["key"] == "gemini-shared-test-key"
        inline_part = captured["body"]["contents"][0]["parts"][1]["inlineData"]
        assert inline_part["mimeType"] == "audio/webm"
        assert len(inline_part["data"]) > 0
        body = res.json()
        assert body["transcript"] == "Saya mengembangkan API FastAPI untuk proyek tim."
        assert body["provider"] == "gemini"
        assert body["model"] == "gemini-2.5-flash"
        assert body["confidence"] is None

        rate_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(429, json={"error": "quota"}))
        )
        with patch("app.services.speech_service.get_shared_http_client", return_value=rate_client):
            res_429 = client.post(
                "/internal/ai/v1/speech/stt",
                files={"file": ("answer.webm", b"audio-data", "audio/webm")},
                data={"language": "id-ID"},
            )
        assert res_429.status_code == 503
        assert res_429.json()["error"]["code"] == "STT_RATE_LIMIT"
    finally:
        asyncio.run(mock_http_client.aclose())
        app.dependency_overrides.clear()

    missing_client = _with_settings(
        _override_settings(
            llm_provider="mock",
            llm_api_key="",
            stt_provider="gemini",
            stt_api_key="",
        )
    )
    try:
        res_missing = missing_client.post(
            "/internal/ai/v1/speech/stt",
            files={"file": ("answer.webm", b"audio-data", "audio/webm")},
            data={"language": "id-ID"},
        )
        assert res_missing.status_code == 503
        assert res_missing.json()["error"]["code"] == "STT_NOT_CONFIGURED"
    finally:
        app.dependency_overrides.clear()
