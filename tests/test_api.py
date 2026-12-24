"""Integration tests for FastAPI endpoints and error contracts."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.routes.evidence import get_llm_client
from app.core.config import Settings, get_settings
from app.llm.base import (
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.mock_client import MockLLMClient
from app.llm.provider_client import OpenAICompatibleLLMClient
from app.main import create_app


@pytest.fixture
def api_app():
    """Provide a fresh FastAPI app instance with isolated dependency overrides."""
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr(""),
        llm_provider="mock",
    )
    yield application
    application.dependency_overrides.clear()


def test_health_check_integration(api_app) -> None:
    """GET /health returns ok status."""
    client = TestClient(api_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "inkarier-ai"}


def test_extract_endpoint_success_with_mock_llm(api_app) -> None:
    """POST /internal/ai/v1/evidence/extract returns valid STAR JSON contract."""
    canned = json.dumps(
        {
            "summary": "Kandidat menjelaskan konflik tim dan langkah koordinasi.",
            "dimensions": {
                "situation": {
                    "evidence": [
                        {
                            "text": "Tim mengalami konflik pembagian tugas.",
                            "quote": "tim saya mengalami konflik pembagian tugas",
                        }
                    ],
                    "missing_information": [],
                },
                "task": {
                    "evidence": [
                        {
                            "text": "Kandidat bertugas mengoordinasi tim.",
                            "quote": "Saya diminta menjadi koordinator",
                        }
                    ],
                    "missing_information": [],
                },
                "action": {
                    "evidence": [
                        {
                            "text": "Kandidat menyusun pembagian ulang tugas.",
                            "quote": "Saya membuat daftar pembagian tugas baru",
                        }
                    ],
                    "missing_information": [],
                },
                "result": {
                    "evidence": [],
                    "missing_information": [
                        "Dampak atau hasil akhir setelah tindakan belum dijelaskan."
                    ],
                },
            },
        }
    )
    api_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr(""),
        llm_provider="mock",
        prompt_version="star_extraction_v2",
    )
    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        response_text=canned
    )
    client = TestClient(api_app)

    response = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-001",
            "question_id": "q-001",
            "question": "Ceritakan pengalaman ketika Anda menyelesaikan konflik dalam tim.",
            "language": "id",
            "transcript": (
                "Pada proyek kuliah, tim saya mengalami konflik pembagian tugas. "
                "Saya diminta menjadi koordinator. Saya membuat daftar pembagian tugas baru."
            ),
            "options": {"include_summary": True},
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "req-001"
    assert body["status"] == "completed"
    assert body["dimensions"]["situation"]["status"] == "SUPPORTED"
    assert body["dimensions"]["result"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["validation"]["all_quotes_verified"] is True
    assert body["metadata"]["prompt_version"] == "star_extraction_v2"
    assert "score" not in body


def test_extract_uses_header_request_id_when_omitted_in_body(api_app) -> None:
    """X-Request-ID header propagates when request_id is not in JSON body."""
    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(api_app)

    response = client.post(
        "/internal/ai/v1/evidence/extract",
        headers={"X-Request-ID": "hono-trace-42"},
        json={
            "question": "Ceritakan proyek Anda.",
            "transcript": "Saat proyek terlambat, saya mengatur ulang jadwal.",
        },
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "hono-trace-42"


def test_extract_rejects_empty_transcript_with_consistent_422(api_app) -> None:
    """Empty transcript returns 422 ErrorResponse without leaking payload."""
    client = TestClient(api_app)
    response = client.post(
        "/internal/ai/v1/evidence/extract",
        headers={"X-Request-ID": "req-422"},
        json={
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "   ",
        },
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["request_id"] == "req-422"


def test_extract_rejects_transcript_over_max_chars(api_app) -> None:
    """Transcript exceeding configured max_transcript_chars returns 422 ErrorResponse."""
    api_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr(""),
        max_transcript_chars=20,
    )
    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(api_app)

    response = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-long",
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "Kalimat ini jelas lebih dari dua puluh karakter.",
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert response.json()["error"]["request_id"] == "req-long"


def test_extract_handles_timeout_and_rate_limit_with_503(api_app) -> None:
    """Provider timeout and rate limit return controlled 503 ErrorResponse."""
    client = TestClient(api_app)

    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMTimeoutError("timeout")
    )
    timeout_resp = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-timeout",
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "Saya memimpin tim kecil di kampus.",
        },
    )
    assert timeout_resp.status_code == 503
    assert timeout_resp.json()["error"]["code"] == "LLM_TIMEOUT"
    assert timeout_resp.json()["error"]["request_id"] == "req-timeout"

    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMRateLimitError("429")
    )
    rate_resp = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-429",
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "Saya memimpin tim kecil di kampus.",
        },
    )
    assert rate_resp.status_code == 503
    assert rate_resp.json()["error"]["code"] == "LLM_RATE_LIMIT"


def test_extract_handles_malformed_json_with_502(api_app) -> None:
    """Malformed LLM output returns controlled 502 ErrorResponse."""
    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        response_text="bukan json"
    )
    client = TestClient(api_app)

    response = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-malformed",
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "Saya menyelesaikan proyek tepat waktu.",
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "LLM_MALFORMED_OUTPUT"
    assert response.json()["error"]["request_id"] == "req-malformed"


def test_extract_provider_error_never_leaks_api_key(api_app) -> None:
    """Upstream provider errors return 502 and never expose the API key."""
    secret = "sk-very-secret-key-123"

    async def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"upstream failed with {secret}")

    api_app.dependency_overrides[get_llm_client] = lambda: OpenAICompatibleLLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://api.groq.com/openai/v1",
        api_key=secret,
        transport=httpx.MockTransport(failing_handler),
    )
    client = TestClient(api_app)

    response = client.post(
        "/internal/ai/v1/evidence/extract",
        json={
            "request_id": "req-provider-err",
            "question": "Ceritakan pengalaman Anda.",
            "transcript": "Saya membantu tim menyelesaikan laporan.",
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "LLM_PROVIDER_ERROR"
    assert secret not in response.text


def test_internal_api_key_protection_when_configured(api_app) -> None:
    """When INTERNAL_API_KEY is set, requests must provide matching X-Internal-API-Key."""
    api_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-shared-secret")
    )
    api_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(api_app)

    payload = {
        "request_id": "req-auth",
        "question": "Ceritakan pengalaman Anda.",
        "transcript": "Saya menyusun agenda rapat mingguan.",
    }

    missing_resp = client.post("/internal/ai/v1/evidence/extract", json=payload)
    assert missing_resp.status_code == 401
    assert missing_resp.json()["error"]["code"] == "UNAUTHORIZED"

    wrong_resp = client.post(
        "/internal/ai/v1/evidence/extract",
        headers={"X-Internal-API-Key": "wrong-secret"},
        json=payload,
    )
    assert wrong_resp.status_code == 401

    ok_resp = client.post(
        "/internal/ai/v1/evidence/extract",
        headers={"X-Internal-API-Key": "hono-shared-secret"},
        json=payload,
    )
    assert ok_resp.status_code == 200
