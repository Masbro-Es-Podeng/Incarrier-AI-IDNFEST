"""Integration tests for POST /internal/ai/v1/interview/evaluate endpoint."""

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.deps import get_llm_client
from app.core.config import Settings, get_settings
from app.llm.base import LLMTimeoutError
from app.llm.mock_client import MockLLMClient
from app.main import create_app


@pytest.fixture
def interview_app():
    """Provide isolated FastAPI app instance for interview evaluation tests."""
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr(""),
        llm_provider="mock",
    )
    yield application
    application.dependency_overrides.clear()


def test_evaluate_full_star_pipeline_with_dynamic_question(interview_app) -> None:
    """Endpoint evaluates dynamic question text, scores deterministically, and writes feedback."""
    canned_extract = json.dumps(
        {
            "summary": "Kandidat menyelesaikan konflik modul tim dengan rapat pemetaan beban kerja.",
            "dimensions": {
                "situation": {
                    "evidence": [
                        {
                            "text": "Tim mengalami konflik pembagian modul.",
                            "quote": "tim saya mengalami konflik karena dua anggota tidak sepakat soal pembagian modul",
                        }
                    ],
                    "missing_information": [],
                    "is_partial": False,
                },
                "task": {
                    "evidence": [
                        {
                            "text": "Kandidat bertugas sebagai ketua kelompok.",
                            "quote": "Sebagai ketua kelompok, tugas saya adalah memastikan proyek tetap selesai tepat waktu",
                        }
                    ],
                    "missing_information": [],
                    "is_partial": False,
                },
                "action": {
                    "evidence": [
                        {
                            "text": "Kandidat memimpin rapat dan membagi ulang tugas.",
                            "quote": "Saya mengadakan rapat evaluasi 30 menit untuk memetakan beban kerja tiap orang, lalu saya membagi ulang tugas secara tertulis",
                        }
                    ],
                    "missing_information": [],
                    "is_partial": False,
                },
                "result": {
                    "evidence": [
                        {
                            "text": "Proyek selesai lebih awal dengan nilai A.",
                            "quote": "Akhirnya semua fitur utama selesai 2 hari sebelum tenggat waktu dan tim mendapat nilai A",
                        }
                    ],
                    "missing_information": [],
                    "is_partial": False,
                },
            },
        }
    )
    interview_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        response_text=canned_extract
    )
    client = TestClient(interview_app)

    response = client.post(
        "/internal/ai/v1/interview/evaluate",
        json={
            "request_id": "eval-001",
            "turn_id": "turn-1",
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "language": "id",
            "source_modality": "voice",
            "transcript_edited": True,
            "transcript": (
                "Pada proyek akhir semester 6, tim saya mengalami konflik karena dua anggota tidak sepakat "
                "soal pembagian modul. Sebagai ketua kelompok, tugas saya adalah memastikan proyek tetap "
                "selesai tepat waktu. Saya mengadakan rapat evaluasi 30 menit untuk memetakan beban kerja "
                "tiap orang, lalu saya membagi ulang tugas secara tertulis. Akhirnya semua fitur utama selesai "
                "2 hari sebelum tenggat waktu dan tim mendapat nilai A."
            ),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "eval-001"
    assert body["turn_id"] == "turn-1"
    assert body["question_id"] == "q-conflict-01"
    assert body["status"] == "completed"
    assert body["scoring"]["overall_status"] == "SCORED"
    assert body["scoring"]["overall_score"] == 4.0
    assert body["scoring"]["overall_percentage"] == 100.0
    assert body["scoring"]["suggested_probe"] is None
    assert body["feedback"]["source"] == "llm_validated"
    assert 1 <= len(body["feedback"]["improvement_actions"]) <= 2
    assert body["metadata"]["rubric_version"] == "rubric_star_v1"
    assert body["metadata"]["question_bank_version"] is None
    assert body["metadata"]["question_version"] is None
    assert body["metadata"]["source_modality"] == "voice"
    assert body["metadata"]["transcript_edited"] is True


def test_evaluate_insufficient_evidence_returns_null_score_and_curated_probe(
    interview_app,
) -> None:
    """Off-topic or insufficient answers return 200 with overall_score=None and curated probe."""
    empty_extract = json.dumps(
        {
            "summary": "Kandidat menyampaikan ketertarikan umum tanpa pengalaman spesifik.",
            "dimensions": {
                "situation": {"evidence": [], "missing_information": ["Belum ada situasi."]},
                "task": {"evidence": [], "missing_information": ["Belum ada tugas."]},
                "action": {"evidence": [], "missing_information": ["Belum ada tindakan."]},
                "result": {"evidence": [], "missing_information": ["Belum ada hasil."]},
            },
        }
    )
    interview_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        response_text=empty_extract
    )
    client = TestClient(interview_app)

    response = client.post(
        "/internal/ai/v1/interview/evaluate",
        json={
            "request_id": "eval-insuff",
            "question_id": "q-conflict-02",
            "question": "Ceritakan saat terjadi perbedaan pendapat dengan rekan tim.",
            "transcript": "Saya tertarik bekerja di perusahaan ini karena budayanya bagus dan saya suka belajar.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["scoring"]["overall_status"] == "INSUFFICIENT_EVIDENCE"
    assert body["scoring"]["overall_score"] is None
    assert body["scoring"]["overall_percentage"] is None
    assert body["scoring"]["suggested_probe"]["source"] == "curated_fallback"
    assert body["feedback"] is not None


def test_evaluate_falls_back_when_feedback_llm_fails(interview_app) -> None:
    """If feedback step fails after extraction succeeds, endpoint still returns 200 with deterministic fallback."""
    call_count = 0

    def responder(prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return json.dumps(
                {
                    "summary": "Kandidat menjelaskan kendala dan tindakan.",
                    "dimensions": {
                        "situation": {
                            "evidence": [
                                {
                                    "text": "Server staging error.",
                                    "quote": "server staging error sebelum demo",
                                }
                            ],
                            "missing_information": [],
                        },
                        "task": {
                            "evidence": [
                                {
                                    "text": "Bertugas merilis aplikasi.",
                                    "quote": "Saya bertugas merilis aplikasi",
                                }
                            ],
                            "missing_information": [],
                        },
                        "action": {
                            "evidence": [],
                            "missing_information": ["Langkah teknis belum rinci."],
                        },
                        "result": {
                            "evidence": [],
                            "missing_information": ["Hasil belum disebutkan."],
                        },
                    },
                }
            )
        raise LLMTimeoutError("Feedback call timed out")

    interview_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        responder=responder
    )
    client = TestClient(interview_app)

    response = client.post(
        "/internal/ai/v1/interview/evaluate",
        json={
            "request_id": "eval-fb-fallback",
            "question_id": "q-deadline-01",
            "question": "Ceritakan pengalaman menyelesaikan proyek saat menghadapi tenggat waktu ketat.",
            "transcript": (
                "Saat lomba aplikasi kampus, server staging error sebelum demo berlangsung. "
                "Saya bertugas merilis aplikasi tersebut tepat waktu agar bisa didemokan."
            ),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["scoring"]["overall_status"] == "SCORED"
    assert body["feedback"]["source"] == "deterministic_fallback"
    assert len(body["feedback"]["validation_warnings"]) == 1


def test_evaluate_rejects_missing_question_for_unknown_question_id(interview_app) -> None:
    """Omitting question with an unknown question_id returns 422 VALIDATION_ERROR."""
    interview_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(interview_app)

    response = client.post(
        "/internal/ai/v1/interview/evaluate",
        json={
            "request_id": "eval-unknown-q",
            "question_id": "q-does-not-exist",
            "transcript": "Saya mengerjakan proyek web app bersama tim.",
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_evaluate_enforces_internal_api_key_and_handles_extraction_timeout(
    interview_app,
) -> None:
    """Endpoint enforces X-Internal-API-Key and maps extraction timeout to 503."""
    interview_app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("hono-secret")
    )
    interview_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMTimeoutError("timed out")
    )
    client = TestClient(interview_app)

    payload = {
        "request_id": "eval-timeout",
        "question_id": "q-conflict-01",
        "question": "Ceritakan pengalaman Anda menyelesaikan konflik dalam tim.",
        "transcript": "Saat proyek, saya memimpin rapat penyelesaian konflik tim.",
    }
    unauth = client.post("/internal/ai/v1/interview/evaluate", json=payload)
    assert unauth.status_code == 401

    timeout_resp = client.post(
        "/internal/ai/v1/interview/evaluate",
        headers={"X-Internal-API-Key": "hono-secret"},
        json=payload,
    )
    assert timeout_resp.status_code == 503
    assert timeout_resp.json()["error"]["code"] == "LLM_TIMEOUT"
