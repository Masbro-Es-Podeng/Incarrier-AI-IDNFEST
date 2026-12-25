"""Integration tests for Realtime Actual-Data Assessment and Learning Path Generator/Grader."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from app.api.deps import get_llm_client
from app.core.config import Settings, get_settings
from app.llm.base import LLMTimeoutError
from app.llm.mock_client import MockLLMClient
from app.main import create_app


@pytest.fixture
def rt_app():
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


_SAMPLE_QUESTION = (
    "Ceritakan pengalaman Anda saat menghadapi konflik di dalam tim "
    "dan bagaimana Anda menyelesaikannya."
)


def test_realtime_assessment_with_telemetry_and_session_snapshot(rt_app) -> None:
    """Computes exact WPM, optimal pacing, filler metrics, provenance, and cumulative snapshot."""
    client = TestClient(rt_app)
    word_count = len(_FULL_STAR_TRANSCRIPT.split())
    duration_seconds = 20.0
    expected_wpm = round(word_count / (duration_seconds / 60.0), 1)

    resp = client.post(
        "/internal/ai/v1/assessment/realtime",
        json={
            "request_id": "rt-1",
            "session_id": "sess-live-1",
            "turn_id": "turn-2",
            "question_id": "q-conflict-01",
            "question": _SAMPLE_QUESTION,
            "transcript": _FULL_STAR_TRANSCRIPT,
            "is_final": True,
            "telemetry": {
                "source_modality": "voice",
                "speaking_duration_seconds": duration_seconds,
                "response_latency_ms": 850,
                "pause_count": 2,
                "transcript_edited": False,
            },
            "previous_turns": [
                {"turn_id": "turn-1", "overall_score": 55.0, "evaluation_status": "SCORED"}
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["assessment_status"] == "SCORED"
    assert data["overall_score"] is not None
    assert data["delivery_metrics"]["word_count"] == word_count
    assert data["delivery_metrics"]["words_per_minute"] == expected_wpm
    assert data["delivery_metrics"]["pacing_status"] == "optimal"
    assert data["delivery_metrics"]["response_latency_ms"] == 850
    assert data["delivery_metrics"]["pause_count"] == 2
    assert data["session_snapshot"]["session_turn_count"] == 2
    assert data["session_snapshot"]["scored_turn_count"] == 2
    assert data["session_snapshot"]["delta_vs_previous_turn"] == round(
        data["overall_score"] - 55.0, 1
    )
    assert data["data_provenance"]["data_source"] == "realtime_actual_data"
    assert data["data_provenance"]["records_processed"] == 2


def test_realtime_assessment_without_duration_does_not_guess_wpm(rt_app) -> None:
    """Missing speaking duration leaves WPM null and pacing_status='not_measured'."""
    client = TestClient(rt_app)
    resp = client.post(
        "/internal/ai/v1/assessment/realtime",
        json={
            "session_id": "sess-live-2",
            "turn_id": "turn-1",
            "question_id": "q-conflict-01",
            "question": _SAMPLE_QUESTION,
            "transcript": _FULL_STAR_TRANSCRIPT,
            "is_final": True,
        },
    )
    assert resp.status_code == 200
    metrics = resp.json()["delivery_metrics"]
    assert metrics["words_per_minute"] is None
    assert metrics["pacing_status"] == "not_measured"


def test_realtime_assessment_streaming_partial_vs_final_insufficient(rt_app) -> None:
    """Short mid-stream transcript returns STREAMING_PARTIAL; final returns INSUFFICIENT_EVIDENCE."""
    client = TestClient(rt_app)
    partial = client.post(
        "/internal/ai/v1/assessment/realtime",
        json={
            "session_id": "sess-stream",
            "turn_id": "turn-1",
            "question_id": "q-conflict-01",
            "question": _SAMPLE_QUESTION,
            "transcript": "Waktu itu di proyek.",
            "is_final": False,
        },
    )
    assert partial.status_code == 200
    assert partial.json()["assessment_status"] == "STREAMING_PARTIAL"
    assert partial.json()["overall_score"] is None
    assert partial.json()["data_provenance"]["is_final"] is False

    final = client.post(
        "/internal/ai/v1/assessment/realtime",
        json={
            "session_id": "sess-stream",
            "turn_id": "turn-1",
            "question_id": "q-conflict-01",
            "question": _SAMPLE_QUESTION,
            "transcript": "Waktu itu di proyek.",
            "is_final": True,
        },
    )
    assert final.status_code == 200
    assert final.json()["assessment_status"] == "INSUFFICIENT_EVIDENCE"
    assert final.json()["overall_score"] is None


def test_learning_path_generate_prioritizes_weakest_dimensions(rt_app) -> None:
    """Generator honors max_modules, questions_per_module, include_test_types, and real weaknesses."""
    client = TestClient(rt_app)
    resp = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "request_id": "lp-gen-1",
            "target_role": "Backend Engineer",
            "experience_level": "entry",
            "dimension_scores": {"situation": 80, "task": 75, "action": 45, "result": 30},
            "recurring_mistakes": ["VAGUE_OR_UNMEASURED_RESULT", "TEAM_ONLY_CONTRIBUTION"],
            "max_modules": 2,
            "questions_per_module": 3,
            "include_test_types": ["multiple_choice", "error_spotting", "star_scenario"],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "llm_validated"
    assert data["focus_dimensions"] == ["result", "action"]
    assert len(data["modules"]) == 2
    for mod in data["modules"]:
        assert len(mod["test_items"]) == 3
        types = {item["test_type"] for item in mod["test_items"]}
        assert types == {"multiple_choice", "error_spotting", "star_scenario"}


def test_learning_path_generate_returns_error_on_llm_failure_without_static_fallback(rt_app) -> None:
    """ADR-015: Generator returns 503 LLM_TIMEOUT on LLM error instead of static fallback modules."""
    rt_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMTimeoutError("Generator timeout")
    )
    client = TestClient(rt_app)
    resp = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "QA Engineer",
            "weak_dimensions": ["action"],
            "max_modules": 2,
            "questions_per_module": 3,
            "include_test_types": ["multiple_choice", "error_spotting", "star_scenario"],
        },
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "LLM_TIMEOUT"


def test_learning_path_grade_test_mixed_items(rt_app) -> None:
    """Grader evaluates MC, error_spotting, and star_scenario using real STAR extraction."""
    client = TestClient(rt_app)
    items = [
        {
            "item_id": "q1",
            "test_type": "multiple_choice",
            "target_dimension": "action",
            "prompt": "Pilih contoh aksi terbaik.",
            "options": [
                {"option_id": "A", "text": "Kami kerja bareng."},
                {"option_id": "B", "text": "Saya memeriksa log lalu memperbaiki query."},
            ],
            "correct_option_id": "B",
            "explanation": "Opsi B menjelaskan aksi personal yang spesifik.",
            "points": 10,
        },
        {
            "item_id": "q2",
            "test_type": "error_spotting",
            "target_dimension": "task",
            "prompt": "Apa kelemahan utama kalimat ini?",
            "context_excerpt": "Kami mengerjakan modul ini.",
            "options": [
                {"option_id": "A", "text": "Peran pribadi tidak jelas."},
                {"option_id": "B", "text": "Sudah sempurna."},
            ],
            "correct_option_id": "A",
            "explanation": "Kata 'kami' menutupi peran pribadi.",
            "points": 10,
        },
        {
            "item_id": "q3",
            "test_type": "star_scenario",
            "target_dimension": "result",
            "prompt": "Ceritakan pengalaman ketika Anda menyelesaikan konflik dalam tim.",
            "explanation": "Gunakan struktur STAR lengkap.",
            "expected_elements": ["situation", "task", "action", "result"],
            "points": 20,
        },
    ]

    resp = client.post(
        "/internal/ai/v1/learning-path/grade-test",
        json={
            "request_id": "grade-1",
            "path_id": "lp-123",
            "module_id": "mod-1",
            "pass_threshold_score": 70.0,
            "items": items,
            "submissions": [
                {"item_id": "q1", "selected_option_id": "B"},
                {"item_id": "q2", "selected_option_id": "B"},  # incorrect
                {"item_id": "q3", "answer_text": _FULL_STAR_TRANSCRIPT},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["max_points"] == 40
    results = {r["item_id"]: r for r in data["item_results"]}
    assert results["q1"]["status"] == "CORRECT"
    assert results["q1"]["earned_points"] == 10.0
    assert results["q2"]["status"] == "INCORRECT"
    assert results["q2"]["earned_points"] == 0.0
    assert results["q3"]["status"] == "SCORED"
    assert results["q3"]["earned_points"] > 0.0
    assert len(results["q3"]["verified_quotes"]) >= 2
    assert "task" in data["weak_dimensions_remaining"]
    assert data["data_provenance"]["data_source"] == "realtime_actual_data"
    assert data["score_percentage"] == round((data["earned_points"] / 40.0) * 100.0, 1)
    assert data["passed"] is (data["score_percentage"] >= 70.0)


def test_realtime_websocket_auth_and_streaming() -> None:
    """WebSocket enforces API key, streams partial/final results, and handles invalid frames."""
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        internal_api_key=SecretStr("ws-secret"),
        llm_provider="mock",
    )
    app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    client = TestClient(app)

    # Unauthorized rejected with close code 1008
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/internal/ai/v1/assessment/realtime/ws"):
            pass
    assert exc_info.value.code == 1008

    # Authorized via header streams partial -> invalid frame -> final SCORED
    with client.websocket_connect(
        "/internal/ai/v1/assessment/realtime/ws",
        headers={"X-Internal-API-Key": "ws-secret"},
    ) as ws:
        ws.send_json(
            {
                "session_id": "ws-sess-1",
                "turn_id": "t1",
                "question_id": "q-conflict-01",
                "question": _SAMPLE_QUESTION,
                "transcript": "Waktu itu di proyek.",
                "is_final": False,
            }
        )
        m1 = ws.receive_json()
        assert m1["assessment_status"] == "STREAMING_PARTIAL"
        assert m1["overall_score"] is None

        # Invalid payload emits VALIDATION_ERROR without closing socket
        ws.send_json({"bad": "payload"})
        m_err = ws.receive_json()
        assert m_err["error"]["code"] == "VALIDATION_ERROR"

        ws.send_json(
            {
                "session_id": "ws-sess-1",
                "turn_id": "t1",
                "question_id": "q-conflict-01",
                "question": _SAMPLE_QUESTION,
                "transcript": _FULL_STAR_TRANSCRIPT,
                "is_final": True,
            }
        )
        m2 = ws.receive_json()
        assert m2["assessment_status"] == "SCORED"
        assert m2["overall_score"] is not None

    # Authorized via ?api_key= query parameter also accepted
    with client.websocket_connect(
        "/internal/ai/v1/assessment/realtime/ws?api_key=ws-secret"
    ) as ws:
        ws.send_json(
            {
                "session_id": "ws-sess-2",
                "turn_id": "t1",
                "question_id": "q-conflict-01",
                "question": _SAMPLE_QUESTION,
                "transcript": _FULL_STAR_TRANSCRIPT,
                "is_final": True,
            }
        )
        assert ws.receive_json()["assessment_status"] == "SCORED"

    app.dependency_overrides.clear()


def test_learning_path_redacted_answer_key_token_security(rt_app) -> None:
    """Redacted items strip correct_option_id; grading verifies HMAC token and ignores spoofing."""
    client = TestClient(rt_app)
    gen = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "Backend Engineer",
            "weak_dimensions": ["action"],
            "max_modules": 1,
            "questions_per_module": 2,
            "include_test_types": ["multiple_choice", "error_spotting"],
            "redact_answer_keys": True,
        },
    )
    assert gen.status_code == 200
    lp = gen.json()
    token = lp["answer_key_token"]
    assert token and "." in token
    mod = lp["modules"][0]
    assert all(item["correct_option_id"] is None for item in mod["test_items"])

    # Attempt to spoof correct_option_id="A" on q1 (true mock key is "B")
    spoofed_items = [dict(item) for item in mod["test_items"]]
    spoofed_items[0]["correct_option_id"] = "A"

    graded = client.post(
        "/internal/ai/v1/learning-path/grade-test",
        json={
            "path_id": lp["path_id"],
            "module_id": mod["module_id"],
            "answer_key_token": token,
            "items": spoofed_items,
            "submissions": [
                {"item_id": spoofed_items[0]["item_id"], "selected_option_id": "A"},
                {"item_id": spoofed_items[1]["item_id"], "selected_option_id": "A"},
            ],
        },
    )
    assert graded.status_code == 200
    res_map = {r["item_id"]: r for r in graded.json()["item_results"]}
    # q1 true key is "B" -> submitting "A" MUST be marked INCORRECT despite spoofed field
    assert res_map[spoofed_items[0]["item_id"]]["status"] == "INCORRECT"
    # q2 (error_spotting) true key is "A" -> submitting "A" is CORRECT
    assert res_map[spoofed_items[1]["item_id"]]["status"] == "CORRECT"

    # Tampered token rejected with 422 VALIDATION_ERROR
    tampered = client.post(
        "/internal/ai/v1/learning-path/grade-test",
        json={
            "path_id": lp["path_id"],
            "module_id": mod["module_id"],
            "answer_key_token": token[:-1] + ("A" if token[-1] != "A" else "B"),
            "items": mod["test_items"],
            "submissions": [
                {"item_id": mod["test_items"][0]["item_id"], "selected_option_id": "B"}
            ],
        },
    )
    assert tampered.status_code == 422
    assert tampered.json()["error"]["code"] == "VALIDATION_ERROR"


def test_learning_path_english_timeout_fails_closed_and_mock_grading_works(rt_app) -> None:
    """ADR-015: LLM timeout fails closed with 503 (no static fallback); English LLM path & grading work."""
    rt_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        error=LLMTimeoutError("Force English LP timeout")
    )
    client = TestClient(rt_app)
    failed = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "Backend Engineer",
            "language": "en",
            "weak_dimensions": ["action"],
            "max_modules": 1,
            "questions_per_module": 2,
            "include_test_types": ["multiple_choice", "error_spotting"],
            "redact_answer_keys": True,
        },
    )
    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "LLM_TIMEOUT"

    rt_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient()
    gen = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "Backend Engineer",
            "language": "en",
            "weak_dimensions": ["action"],
            "max_modules": 1,
            "questions_per_module": 2,
            "include_test_types": ["multiple_choice", "error_spotting"],
            "redact_answer_keys": True,
        },
    )
    assert gen.status_code == 200
    lp = gen.json()
    mod = lp["modules"][0]
    graded = client.post(
        "/internal/ai/v1/learning-path/grade-test",
        json={
            "path_id": lp["path_id"],
            "module_id": mod["module_id"],
            "language": "en",
            "answer_key_token": lp["answer_key_token"],
            "items": mod["test_items"],
            "submissions": [
                {"item_id": mod["test_items"][0]["item_id"], "selected_option_id": "B"},
                {"item_id": mod["test_items"][1]["item_id"], "selected_option_id": "B"},
            ],
        },
    )
    assert graded.status_code == 200
    res = graded.json()["item_results"]
    assert res[0]["feedback"].startswith("Correct!")
    assert res[1]["feedback"].startswith("Incorrect")


def test_learning_path_normalizes_minor_llm_difficulty_and_option_case_without_fallback(rt_app) -> None:
    """Phase 6D regression: minor LLM casing/alias quirks normalize cleanly; malformed root still fails 502."""
    import json

    canned = json.dumps(
        {
            "summary": "Fokus meningkatkan dampak terukur pada Result.",
            "modules": [
                {
                    "module_id": "mod-1",
                    "order": 1,
                    "title": "Dampak Terukur",
                    "target_dimension": "RESULT",
                    "priority": "HIGH",
                    "objective": "Menulis hasil konkret.",
                    "estimated_minutes": 20,
                    "pass_threshold_score": 70,
                    "practice_tips": ["Sertakan metrik."],
                    "test_items": [
                        {
                            "item_id": "q1",
                            "test_type": "multiple_choice",
                            "target_dimension": "RESULT",
                            "difficulty": "beginner",
                            "prompt": "Pilih kalimat Result terbaik.",
                            "options": [
                                {"option_id": "a", "text": "Berjalan baik."},
                                {"option_id": "b", "text": "Latensi turun 80%."},
                            ],
                            "correct_option_id": "b",
                            "explanation": "Opsi B terukur.",
                            "expected_elements": [],
                            "points": 50,
                        }
                    ],
                }
            ],
        }
    )
    rt_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(responder=lambda _: canned)
    client = TestClient(rt_app)
    ok = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "Backend Engineer",
            "experience_level": "junior",
            "language": "id",
            "weak_dimensions": ["result"],
            "max_modules": 1,
            "questions_per_module": 1,
            "include_test_types": ["multiple_choice"],
            "redact_answer_keys": False,
        },
    )
    assert ok.status_code == 200
    item = ok.json()["modules"][0]["test_items"][0]
    assert item["difficulty"] == "junior"
    assert item["correct_option_id"] == "B"
    assert item["target_dimension"] == "result"

    # Truly invalid JSON still fails closed with 502 (no static fallback)
    rt_app.dependency_overrides[get_llm_client] = lambda: MockLLMClient(
        responder=lambda _: "not-valid-json"
    )
    bad = client.post(
        "/internal/ai/v1/learning-path/generate",
        json={
            "target_role": "Backend Engineer",
            "experience_level": "junior",
            "language": "id",
            "weak_dimensions": ["result"],
            "max_modules": 1,
            "questions_per_module": 1,
            "include_test_types": ["multiple_choice"],
        },
    )
    assert bad.status_code == 502
