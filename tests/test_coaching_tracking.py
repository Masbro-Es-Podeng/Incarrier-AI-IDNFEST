"""Integration tests for Review, Summary, Instructor/Mistakes, and Tracking endpoints."""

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
def ai_app():
    """Provide isolated FastAPI app with empty internal_api_key for functional tests."""
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr(""),
        llm_provider="mock",
    )
    application.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    yield application
    application.dependency_overrides.clear()


_FULL_STAR_TRANSCRIPT = (
    "Saat proyek akhir semester 6, tim saya mengalami konflik pembagian modul backend dan frontend. "
    "Saya diminta menjadi koordinator tim untuk memastikan jadwal tetap aman. "
    "Saya membuat rapat pemetaan beban kerja lalu saya membagi ulang modul berdasarkan keahlian anggota. "
    "Hasilnya proyek selesai tepat waktu dan seluruh 4 fitur utama berjalan lancar tanpa konflik lagi."
)


def test_review_single_full_star_transcript(ai_app) -> None:
    """POST /internal/ai/v1/coaching/review evaluates raw transcript with provenance."""
    client = TestClient(ai_app)
    resp = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "request_id": "rev-1",
            "session_id": "sess-1",
            "target_role": "Backend Developer",
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": _FULL_STAR_TRANSCRIPT,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["request_id"] == "rev-1"
    assert data["verdict"] in {"READY", "NEEDS_IMPROVEMENT"}
    assert data["overall_score"] is not None
    assert data["source"] == "llm_validated"
    assert data["data_provenance"]["data_source"] == "realtime_actual_data"
    assert data["data_provenance"]["records_processed"] == 1
    assert data["data_provenance"]["verified_quotes_count"] >= 2
    assert len(data["dimension_reviews"]) == 6


def test_review_multi_turn_and_insufficient_evidence(ai_app) -> None:
    """Review handles pre-scored multi-turn input and returns INSUFFICIENT_EVIDENCE when unscored."""
    client = TestClient(ai_app)

    multi = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "session_id": "sess-multi",
            "target_role": "Product Manager",
            "turns": [
                {
                    "turn_id": "t1",
                    "overall_score": 80.0,
                    "dimension_scores": {"situation": 80, "task": 75, "action": 85, "result": 80},
                    "verified_quotes": ["Saya memimpin rapat sprint mingguan."],
                },
                {
                    "turn_id": "t2",
                    "overall_score": 82.0,
                    "dimension_scores": {"situation": 75, "task": 80, "action": 85, "result": 85},
                    "verified_quotes": ["Hasilnya keterlambatan berkurang 30%."],
                },
            ],
        },
    )
    assert multi.status_code == 200
    assert multi.json()["verdict"] == "READY"
    assert multi.json()["overall_score"] == 81.0

    insuff = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": "Saya suka kerja tim.",
        },
    )
    assert insuff.status_code == 200
    assert insuff.json()["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert insuff.json()["overall_score"] is None


def test_review_falls_back_on_coaching_llm_timeout(ai_app) -> None:
    """If coaching narrative LLM times out, deterministic fallback still returns 200."""
    base_mock = MockLLMClient()

    def responder(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            raise LLMTimeoutError("Coaching LLM timed out")
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=responder)
    client = TestClient(ai_app)
    resp = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "request_id": "rev-fb",
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": _FULL_STAR_TRANSCRIPT,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["source"] == "deterministic_fallback"
    assert resp.json()["overall_score"] is not None


@pytest.mark.parametrize("style", ["brief", "detailed", "bullet_points"])
def test_summary_styles_and_fallback(ai_app, style: str) -> None:
    """POST /internal/ai/v1/coaching/summary respects styles and aggregates real metrics."""
    base_mock = MockLLMClient()

    def responder(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            raise LLMTimeoutError("Force fallback to inspect style formatting")
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=responder)
    client = TestClient(ai_app)
    resp = client.post(
        "/internal/ai/v1/coaching/summary",
        json={
            "target_role": "Software Engineer",
            "style": style,
            "turns": [
                {
                    "turn_id": "t1",
                    "overall_score": 70.0,
                    "dimension_scores": {"action": 80, "result": 50},
                    "verified_quotes": ["Saya menulis unit test."],
                },
                {
                    "turn_id": "t2",
                    "overall_score": 80.0,
                    "dimension_scores": {"action": 85, "result": 60},
                    "verified_quotes": ["Bug produksi berkurang."],
                },
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["style"] == style
    assert data["metrics"]["average_score"] == 75.0
    assert data["metrics"]["strongest_dimension"] == "action"
    assert data["metrics"]["weakest_dimension"] == "result"
    assert data["source"] == "deterministic_fallback"
    if style == "bullet_points":
        assert data["executive_summary"].startswith("- ")


def test_instructor_detects_team_only_missing_and_fillers(ai_app) -> None:
    """POST /internal/ai/v1/coaching/instructor diagnoses real mistakes honestly."""
    canned_extract = json.dumps(
        {
            "summary": "Tim mengalami masalah dan kami memperbaiki.",
            "dimensions": {
                "situation": {
                    "evidence": [
                        {
                            "text": "Server mengalami gangguan.",
                            "quote": "saat proyek kampus server mengalami gangguan",
                        }
                    ],
                    "missing_information": [],
                },
                "task": {
                    "evidence": [
                        {
                            "text": "Tugas tim.",
                            "quote": "kami diminta memperbaiki layanan",
                        }
                    ],
                    "missing_information": [],
                },
                "action": {
                    "evidence": [
                        {
                            "text": "Aksi tim.",
                            "quote": "kami berdiskusi dan mengatur ulang konfigurasi",
                        }
                    ],
                    "missing_information": [],
                },
                "result": {"evidence": [], "missing_information": ["Hasil belum disebutkan."]},
            },
        }
    )
    base_mock = MockLLMClient()

    def responder(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            return base_mock._build_mock_coaching_json(prompt)
        return canned_extract

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=responder)
    client = TestClient(ai_app)

    transcript = (
        "Emm anu saat proyek kampus server mengalami gangguan eee hmm "
        "kami diminta memperbaiki layanan. Eee kami berdiskusi dan mengatur ulang konfigurasi."
    )
    resp = client.post(
        "/internal/ai/v1/coaching/instructor",
        json={
            "request_id": "inst-1",
            "question_id": "q-problem-01",
            "question": "Ceritakan masalah teknis yang pernah Anda selesaikan bersama tim.",
            "transcript": transcript,
            "user_question": "Kenapa skor Action saya rendah?",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    codes = {m["code"] for m in data["mistakes"]}
    assert "TEAM_ONLY_CONTRIBUTION" in codes
    assert "MISSING_STAR_DIMENSION" in codes
    assert "EXCESSIVE_FILLER_WORDS" in codes
    assert "[" in data["answer_structure_template"]
    assert "lengkapi" in data["answer_structure_template"].lower()
    assert data["mistake_count_by_severity"]["high"] >= 1


def test_tracking_analyze_chronological_trends_and_mistakes(ai_app) -> None:
    """POST /internal/ai/v1/tracking/analyze sorts records and handles naive/aware timestamps."""
    client = TestClient(ai_app)
    resp = client.post(
        "/internal/ai/v1/tracking/analyze",
        json={
            "request_id": "trk-1",
            "user_id": "user-42",
            "target_role": "Backend Developer",
            "records": [
                {
                    "record_id": "r3",
                    "record_type": "interview_session",
                    "recorded_at": "2026-12-20T10:00:00+00:00",
                    "overall_score": 82.0,
                    "dimension_scores": {"action": 85, "result": 70, "clarity": 80},
                    "evaluation_status": "SCORED",
                    "mistake_codes": ["VAGUE_OR_UNMEASURED_RESULT"],
                },
                {
                    "record_id": "r1",
                    "record_type": "interview_session",
                    "recorded_at": "2026-12-01T10:00:00",
                    "overall_score": 55.0,
                    "dimension_scores": {"action": 50, "result": 40, "communication_clarity": 60},
                    "evaluation_status": "SCORED",
                    "mistake_codes": ["TEAM_ONLY_CONTRIBUTION", "VAGUE_OR_UNMEASURED_RESULT"],
                },
                {
                    "record_id": "r2",
                    "record_type": "learning_test",
                    "recorded_at": "2026-12-10T10:00:00Z",
                    "overall_score": 68.0,
                    "dimension_scores": {"action": 70, "result": 55, "communication_clarity": 70},
                    "evaluation_status": "SCORED",
                    "mistake_codes": ["TEAM_ONLY_CONTRIBUTION"],
                },
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert [p["record_id"] for p in data["timeline"]] == ["r1", "r2", "r3"]
    assert data["trend"] == "improving"
    assert data["score_summary"]["delta_from_start"] == 27.0
    assert data["score_summary"]["recent_vs_previous_delta"] == 14.0
    assert data["readiness_level"] == "almost_ready"
    mistake_status = {m["code"]: m["status"] for m in data["recurring_mistakes"]}
    assert mistake_status["VAGUE_OR_UNMEASURED_RESULT"] == "persistent"
    assert mistake_status["TEAM_ONLY_CONTRIBUTION"] == "improving"


def test_tracking_insufficient_data_and_declining(ai_app) -> None:
    """Tracking handles single unscored record and declining trend."""
    client = TestClient(ai_app)
    single = client.post(
        "/internal/ai/v1/tracking/analyze",
        json={
            "user_id": "u-1",
            "records": [
                {
                    "record_id": "only-1",
                    "recorded_at": "2026-12-01T10:00:00Z",
                    "overall_score": None,
                    "evaluation_status": "INSUFFICIENT_EVIDENCE",
                }
            ],
        },
    )
    assert single.status_code == 200
    assert single.json()["trend"] == "insufficient_data"
    assert single.json()["readiness_level"] == "insufficient_data"

    declining = client.post(
        "/internal/ai/v1/tracking/analyze",
        json={
            "user_id": "u-2",
            "records": [
                {
                    "record_id": "a",
                    "recorded_at": "2026-12-01T10:00:00Z",
                    "overall_score": 80.0,
                },
                {
                    "record_id": "b",
                    "recorded_at": "2026-12-02T10:00:00Z",
                    "overall_score": 65.0,
                },
            ],
        },
    )
    assert declining.status_code == 200
    assert declining.json()["trend"] == "declining"


def test_ai_features_auth_and_validation() -> None:
    """All new endpoints enforce INTERNAL_API_KEY and return 422 on invalid input."""
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("top-secret-key"),
        llm_provider="mock",
    )
    app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(app)

    unauth = client.post(
        "/internal/ai/v1/tracking/analyze",
        json={
            "user_id": "u-1",
            "records": [{"record_id": "r1", "recorded_at": "2026-12-01T00:00:00Z"}],
        },
    )
    assert unauth.status_code == 401

    bearer_ok = client.post(
        "/internal/ai/v1/tracking/analyze",
        headers={"Authorization": "Bearer top-secret-key"},
        json={
            "user_id": "u-1",
            "records": [{"record_id": "r1", "recorded_at": "2026-12-01T00:00:00Z"}],
        },
    )
    assert bearer_ok.status_code == 200

    xkey_ok = client.post(
        "/internal/ai/v1/tracking/analyze",
        headers={"X-Internal-API-Key": "top-secret-key"},
        json={
            "user_id": "u-1",
            "records": [{"record_id": "r1", "recorded_at": "2026-12-01T00:00:00Z"}],
        },
    )
    assert xkey_ok.status_code == 200

    unknown_q = client.post(
        "/internal/ai/v1/coaching/instructor",
        headers={"X-Internal-API-Key": "top-secret-key"},
        json={
            "question_id": "q-does-not-exist",
            "transcript": "Saya mengerjakan proyek ini.",
        },
    )
    assert unknown_q.status_code == 422
    assert unknown_q.json()["error"]["code"] == "VALIDATION_ERROR"

    app.dependency_overrides.clear()


def test_coaching_guard_rejects_forbidden_claim_fake_score_and_fake_quote(ai_app) -> None:
    """Anti-hallucination guard forces deterministic fallback with validation_warnings."""
    base_mock = MockLLMClient()

    # 1. Forbidden HR guarantee claim on review
    def bad_claim(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            return json.dumps(
                {
                    "review_narrative": "Selamat, Anda dijamin lolos HR resmi!",
                    "strengths": [],
                    "improvement_areas": ["Pertahankan."],
                    "actionable_checklist": ["Terus berlatih."],
                }
            )
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=bad_claim)
    client = TestClient(ai_app)
    r1 = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": _FULL_STAR_TRANSCRIPT,
        },
    )
    assert r1.status_code == 200
    assert r1.json()["source"] == "deterministic_fallback"
    assert len(r1.json()["validation_warnings"]) >= 1

    # 2. Fabricated numeric score when overall_score is None on summary
    def fake_score(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            return json.dumps(
                {
                    "executive_summary": "Skor akhir Anda adalah 85/100.",
                    "key_points": ["Bagus."],
                    "top_gaps": ["Lengkapi STAR."],
                    "next_focus": "Latihan lagi.",
                }
            )
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=fake_score)
    r2 = client.post(
        "/internal/ai/v1/coaching/summary",
        json={
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": "Saya suka kerja tim.",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["source"] == "deterministic_fallback"
    assert len(r2.json()["validation_warnings"]) >= 1

    # 3. Fabricated quoted snippet not in verified quotes on instructor
    def fake_quote(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            return json.dumps(
                {
                    "instructor_guidance": 'Bagus ketika Anda bilang "saya menyelamatkan perusahaan dari kerugian besar".',
                    "step_by_step_fix": ["Perbaiki detail."],
                    "practice_drill": "Ulangi jawaban.",
                }
            )
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=fake_quote)
    r3 = client.post(
        "/internal/ai/v1/coaching/instructor",
        json={
            "question_id": "q-conflict-01",
            "question": "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
            "transcript": _FULL_STAR_TRANSCRIPT,
        },
    )
    assert r3.status_code == 200
    assert r3.json()["source"] == "deterministic_fallback"
    assert len(r3.json()["validation_warnings"]) >= 1


def test_bilingual_english_fallbacks_and_tracking(ai_app) -> None:
    """When language='en', deterministic fallback text, mistakes, and tracking insights use English."""
    base_mock = MockLLMClient()

    def timeout_coaching(prompt: str) -> str:
        if "COACHING_MODE:" in prompt:
            raise LLMTimeoutError("Force English fallback")
        return base_mock._build_verbatim_mock_json(
            base_mock._extract_transcript_block(prompt)
        )

    ai_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        responder=timeout_coaching
    )
    client = TestClient(ai_app)

    rev = client.post(
        "/internal/ai/v1/coaching/review",
        json={
            "language": "en",
            "question_id": "q-conflict-01",
            "question": "Tell me about a time you resolved a conflict within your team.",
            "transcript": "I like teamwork.",
        },
    )
    assert rev.status_code == 200
    assert "insufficient" in rev.json()["review_narrative"].lower() or "not yet sufficient" in rev.json()["review_narrative"].lower()

    inst = client.post(
        "/internal/ai/v1/coaching/instructor",
        json={
            "language": "en",
            "question_id": "q-conflict-01",
            "question": "Tell me about a time you resolved a conflict within your team.",
            "transcript": "I like teamwork.",
        },
    )
    assert inst.status_code == 200
    assert any("too short" in m["title"].lower() for m in inst.json()["mistakes"])
    assert "missing" in inst.json()["answer_structure_template"].lower()

    trk = client.post(
        "/internal/ai/v1/tracking/analyze",
        json={
            "user_id": "u-en",
            "language": "en",
            "records": [
                {
                    "record_id": "r1",
                    "recorded_at": "2026-12-01T00:00:00Z",
                    "overall_score": 60.0,
                    "dimension_scores": {"action": 55.0},
                },
                {
                    "record_id": "r2",
                    "recorded_at": "2026-12-05T00:00:00Z",
                    "overall_score": 78.0,
                    "dimension_scores": {"action": 78.0},
                },
            ],
        },
    )
    assert trk.status_code == 200
    assert "average score" in trk.json()["insights"][0].lower()


def test_openapi_exposes_swagger_security_schemes(ai_app) -> None:
    """OpenAPI schema declares APIKeyHeader and HTTPBearer so Swagger Authorize button works."""
    client = TestClient(ai_app)
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    scheme_types = {s["type"] for s in schemes.values()}
    assert "apiKey" in scheme_types
    assert "http" in scheme_types
    review_op = schema["paths"]["/internal/ai/v1/coaching/review"]["post"]
    assert "security" in review_op and len(review_op["security"]) >= 1
