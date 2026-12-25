"""Integration tests verifying strict compatibility with Incarier-Be-IDNFEST (Hono.js)."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.deps import get_llm_client
from app.core.config import Settings, get_settings
from app.llm.mock_client import MockLLMClient
from app.main import create_app
from app.services.hono_adapter import clear_next_question_cache


@pytest.fixture
def hono_app():
    """Provide isolated FastAPI app and clear idempotency cache between tests."""
    clear_next_question_cache()
    application = create_app()
    yield application
    application.dependency_overrides.clear()
    clear_next_question_cache()


def test_hono_evidence_extractions_contract_and_bearer_auth(hono_app) -> None:
    """POST /internal/v1/evidence-extractions enforces Bearer auth and returns exact verbatim substrings."""
    canned = json.dumps(
        {
            "summary": "Kandidat menjelaskan kendala server dan perbaikan database.",
            "dimensions": {
                "situation": {
                    "evidence": [
                        {
                            "text": "Endpoint mengalami error saat tugas akhir.",
                            "quote": "SAAT PROYEK TUGAS AKHIR KAMPUS, ENDPOINT PENDAFTARAN MENGALAMI ERROR 500",
                        }
                    ],
                    "missing_information": [],
                },
                "task": {
                    "evidence": [
                        {
                            "text": "Bertanggung jawab memperbaiki backend.",
                            "quote": "Saya bertanggung jawab memperbaiki layanan backend",
                        }
                    ],
                    "missing_information": [],
                },
                "action": {
                    "evidence": [
                        {
                            "text": "Memeriksa log dan menambah index.",
                            "quote": "Saya memeriksa log PostgreSQL, menemukan query lambat, lalu saya menambahkan index",
                        }
                    ],
                    "missing_information": [],
                },
                "result": {
                    "evidence": [
                        {
                            "text": "Latensi turun.",
                            "quote": "Hasilnya waktu respons turun dari 2 detik menjadi 120 ms",
                        }
                    ],
                    "missing_information": [],
                },
            },
        }
    )

    hono_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-be-secret")
    )
    hono_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        response_text=canned
    )
    client = TestClient(hono_app)

    transcript = (
        "Saat proyek tugas akhir kampus, endpoint pendaftaran mengalami error 500. "
        "Saya bertanggung jawab memperbaiki layanan backend. "
        "Saya memeriksa log PostgreSQL, menemukan query lambat, lalu saya menambahkan index. "
        "Hasilnya waktu respons turun dari 2 detik menjadi 120 ms."
    )
    payload = {
        "request_id": "req-hono-1",
        "session_id": "11111111-1111-4111-8111-111111111111",
        "turn_id": "22222222-2222-4222-8222-222222222222",
        "attempt_id": "33333333-3333-4333-8333-333333333333",
        "target_role": "Backend Developer",
        "company_name": "PT Contoh Teknologi",
        "job_description": "Membangun REST API dengan Node.js dan PostgreSQL.",
        "experience_level": "beginner",
        "interview_type": "technical",
        "question": "Ceritakan saat kamu memperbaiki bug yang cukup sulit pada API atau database.",
        "locale": "id-ID",
        "transcript": transcript,
        "transcript_version": 1,
        "question_version": "turn-1",
        "rubric_version": "ai-default",
        "model_manifest_version": "ai-service-unpinned",
        "dimensions": ["situation", "task", "action", "result", "relevance", "clarity"],
    }

    unauth = client.post("/internal/v1/evidence-extractions", json=payload)
    assert unauth.status_code == 401

    resp = client.post(
        "/internal/v1/evidence-extractions",
        headers={
            "Authorization": "Bearer hono-be-secret",
            "X-Request-Id": "req-hono-1",
            "Idempotency-Key": "idem-eval-1",
        },
        json=payload,
    )
    assert resp.status_code == 200
    body = resp.json()

    expected_keys = {
        "request_id",
        "extraction_status",
        "evidence",
        "missing_aspects",
        "feedback_draft",
        "improvement_tips",
        "improved_example",
        "model_manifest_version",
        "prompt_version",
        "overall_score",
        "dimension_scores",
        "strengths",
        "weaknesses",
        "star_analysis",
        "evaluation_version",
    }
    assert set(body.keys()) == expected_keys
    assert body["request_id"] == "req-hono-1"
    assert body["extraction_status"] == "COMPLETED"
    assert body["overall_score"] is not None

    # Every EVIDENCE_FOUND quote must match transcript.slice(start_offset, end_offset) === quote
    found_items = [item for item in body["evidence"] if item["status"] == "EVIDENCE_FOUND"]
    assert len(found_items) >= 4
    for item in found_items:
        start = item["start_offset"]
        end = item["end_offset"]
        assert start is not None and end is not None
        assert transcript[start:end] == item["quote"]


def test_hono_next_question_first_turn_followup_and_idempotency(hono_app) -> None:
    """POST /internal/v1/interview/next-question handles turn 1, follow-up, and Idempotency-Key."""
    hono_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-be-secret")
    )
    hono_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(hono_app)
    headers = {
        "Authorization": "Bearer hono-be-secret",
        "X-Request-Id": "req-nq-1",
        "Idempotency-Key": "idem-nq-1",
    }

    first_payload = {
        "request_id": "req-nq-1",
        "session_id": "7f3a1b2c-4d5e-4f6a-8b9c-0d1e2f3a4b5c",
        "locale": "id-ID",
        "max_questions": 5,
        "current_question_count": 0,
        "interview_context": {
            "target_role": "Backend Engineer",
            "company_name": "PT Nusantara Digital",
            "job_description": "Membangun REST API dengan TypeScript dan PostgreSQL.",
            "experience_level": "beginner",
            "interview_type": "technical",
            "additional_context": None,
        },
        "candidate_profile": {
            "education_context": "S1 Teknik Informatika",
            "major": "Teknik Informatika",
            "work_experience": None,
            "organization_experience": "Himpunan",
            "project_experience": "API pendaftaran event kampus",
            "highlighted_skills": ["TypeScript", "PostgreSQL"],
        },
        "conversation_history": [],
    }

    r1 = client.post("/internal/v1/interview/next-question", headers=headers, json=first_payload)
    assert r1.status_code == 200
    b1 = r1.json()
    assert set(b1.keys()) == {"request_id", "question", "prompt_version", "model_manifest_version"}
    assert b1["question"]["is_follow_up"] is False
    assert b1["question"]["parent_turn_id"] is None

    # Idempotency replay returns identical question even if request_id changes
    r1_replay = client.post(
        "/internal/v1/interview/next-question",
        headers=headers,
        json={**first_payload, "request_id": "req-nq-1-retry"},
    )
    assert r1_replay.status_code == 200
    assert r1_replay.json()["question"] == b1["question"]

    # Turn 2 after INSUFFICIENT_EVIDENCE triggers follow-up referencing valid turn_id UUID
    turn_1_uuid = "a1111111-1111-4111-8111-111111111111"
    second_payload = {
        **first_payload,
        "request_id": "req-nq-2",
        "current_question_count": 1,
        "conversation_history": [
            {
                "turn_id": turn_1_uuid,
                "turn_order": 1,
                "question_text": b1["question"]["question_text"],
                "question_type": b1["question"]["question_type"],
                "is_follow_up": False,
                "parent_turn_id": None,
                "transcript": "Saya bikin API event kampus.",
                "evaluation_status": "INSUFFICIENT_EVIDENCE",
                "evaluation_summary": "Kurang detail action dan result.",
                "overall_score": None,
                "missing_aspects": ["Langkah teknis belum dijelaskan."],
                "relevant_evidence": [],
            }
        ],
    }
    r2 = client.post(
        "/internal/v1/interview/next-question",
        headers={"Authorization": "Bearer hono-be-secret", "Idempotency-Key": "idem-nq-2"},
        json=second_payload,
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["question"]["is_follow_up"] is True
    assert b2["question"]["parent_turn_id"] == turn_1_uuid


def test_hono_session_report_endpoint_strict_contract(hono_app) -> None:
    """POST /internal/v1/interview/reports aggregates scores and complies with strict schema."""
    hono_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-be-secret")
    )
    hono_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(hono_app)

    resp = client.post(
        "/internal/v1/interview/reports",
        headers={"Authorization": "Bearer hono-be-secret"},
        json={
            "request_id": "req-rep-1",
            "session_id": "7f3a1b2c-4d5e-4f6a-8b9c-0d1e2f3a4b5c",
            "target_role": "Backend Engineer",
            "company_name": None,
            "experience_level": "beginner",
            "interview_type": "technical",
            "locale": "id-ID",
            "turns": [
                {
                    "turn_id": "a1111111-1111-4111-8111-111111111111",
                    "turn_order": 1,
                    "question_text": "Ceritakan proyek API Anda.",
                    "transcript": "Saya membuat API dan menguji endpoint.",
                    "evaluation_status": "SUFFICIENT",
                    "overall_score": 80,
                },
                {
                    "turn_id": "b2222222-2222-4222-8222-222222222222",
                    "turn_order": 2,
                    "question_text": "Ceritakan kerja tim Anda.",
                    "transcript": "Saya ikut membantu.",
                    "evaluation_status": "INSUFFICIENT_EVIDENCE",
                    "overall_score": None,
                },
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "request_id",
        "overall_score",
        "dimension_scores",
        "strengths",
        "weaknesses",
        "improvement_suggestions",
        "summary_text",
        "star_analysis",
        "evaluation_version",
        "model_manifest_version",
    }
    assert body["overall_score"] == 80.0
    assert body["summary_text"] is not None


def test_hono_session_report_returns_503_on_llm_error_without_static_fallback(hono_app) -> None:
    """ADR-015: Session report failure returns 503 instead of hardcoded fallback summary."""
    from app.llm.base import LLMTimeoutError

    hono_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-be-secret")
    )
    hono_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMTimeoutError("Report synthesis timed out")
    )
    client = TestClient(hono_app)

    resp = client.post(
        "/internal/v1/interview/reports",
        headers={"Authorization": "Bearer hono-be-secret"},
        json={
            "request_id": "req-rep-fail",
            "session_id": "7f3a1b2c-4d5e-4f6a-8b9c-0d1e2f3a4b5c",
            "target_role": "Backend Engineer",
            "company_name": None,
            "experience_level": "beginner",
            "interview_type": "technical",
            "locale": "en-US",
            "turns": [],
        },
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "LLM_TIMEOUT"
