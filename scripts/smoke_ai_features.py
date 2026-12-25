"""Live-provider or mock smoke test runner for all 6 new AI features.

Usage:
    python -m scripts.smoke_ai_features
"""

import asyncio
from datetime import datetime, timezone
import sys
import time

from app.core.config import get_settings
from app.llm.provider_client import close_shared_http_clients, create_llm_client
from app.schemas.coaching import (
    InstructorRequest,
    ReviewRequest,
    SummaryRequest,
    TrackingAnalyzeRequest,
    TrackingRecordInput,
)
from app.schemas.learning_path import (
    LearningPathGenerateRequest,
    LearningPathGradeRequest,
    RealtimeAssessmentRequest,
    RealtimeTelemetry,
    TestAnswerSubmission,
)
from app.services.coaching_service import CoachingService, analyze_tracking
from app.services.learning_path_service import LearningPathService
from app.services.realtime_assessor import RealtimeAssessorService

_SAMPLE_TRANSCRIPT = (
    "Saat proyek akhir semester 6, tim saya mengalami konflik pembagian modul backend dan frontend. "
    "Saya diminta menjadi koordinator tim untuk memastikan jadwal tetap aman. "
    "Saya membuat rapat pemetaan beban kerja lalu saya membagi ulang modul berdasarkan keahlian anggota. "
    "Hasilnya proyek selesai tepat waktu dan seluruh 4 fitur utama berjalan lancar tanpa konflik lagi."
)


async def run_smoke() -> int:
    settings = get_settings()
    llm_client = create_llm_client(settings)
    coaching = CoachingService(llm_client=llm_client, settings=settings)
    realtime = RealtimeAssessorService(llm_client=llm_client, settings=settings)
    learning_path = LearningPathService(llm_client=llm_client, settings=settings)

    print(f"Smoke test using provider={settings.llm_provider} model={llm_client.model_name}")
    failures = 0

    async def run_check(name: str, coro):
        nonlocal failures
        start = time.perf_counter()
        try:
            res = await coro
            ms = (time.perf_counter() - start) * 1000.0
            source = getattr(res, "source", "deterministic")
            print(f"[PASS] {name:26s} {ms:7.1f} ms  source={source}")
            return res
        except Exception as exc:
            ms = (time.perf_counter() - start) * 1000.0
            failures += 1
            print(f"[FAIL] {name:26s} {ms:7.1f} ms  error={type(exc).__name__}: {exc}")
            return None

    try:
        await run_check(
            "coaching/review",
            coaching.review(
                ReviewRequest(
                    request_id="smoke-review",
                    target_role="Backend Developer",
                    question_id="q-conflict-01",
                    question="Ceritakan pengalaman saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
                    transcript=_SAMPLE_TRANSCRIPT,
                )
            ),
        )

        await run_check(
            "coaching/summary",
            coaching.summarize(
                SummaryRequest(
                    request_id="smoke-summary",
                    target_role="Backend Developer",
                    style="brief",
                    question_id="q-conflict-01",
                    question="Ceritakan pengalaman saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
                    transcript=_SAMPLE_TRANSCRIPT,
                )
            ),
        )

        await run_check(
            "coaching/instructor",
            coaching.instruct(
                InstructorRequest(
                    request_id="smoke-instructor",
                    target_role="Backend Developer",
                    question_id="q-conflict-01",
                    question="Ceritakan pengalaman saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
                    transcript=_SAMPLE_TRANSCRIPT,
                    user_question="Apa yang paling perlu ditingkatkan?",
                )
            ),
        )

        async def _run_tracking():
            return analyze_tracking(
                TrackingAnalyzeRequest(
                    request_id="smoke-tracking",
                    user_id="smoke-user",
                    target_role="Backend Developer",
                    records=[
                        TrackingRecordInput(
                            record_id="r1",
                            recorded_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
                            overall_score=58.0,
                            dimension_scores={"action": 50.0, "result": 45.0},
                            mistake_codes=["TEAM_ONLY_CONTRIBUTION"],
                        ),
                        TrackingRecordInput(
                            record_id="r2",
                            recorded_at=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
                            overall_score=76.0,
                            dimension_scores={"action": 75.0, "result": 70.0},
                            mistake_codes=[],
                        ),
                    ],
                )
            )

        await run_check("tracking/analyze", _run_tracking())

        await run_check(
            "assessment/realtime",
            realtime.assess(
                RealtimeAssessmentRequest(
                    request_id="smoke-rt",
                    session_id="smoke-sess",
                    turn_id="smoke-turn-1",
                    question_id="q-conflict-01",
                    question="Ceritakan pengalaman saat menghadapi konflik di dalam tim dan bagaimana Anda menyelesaikannya.",
                    transcript=_SAMPLE_TRANSCRIPT,
                    is_final=True,
                    telemetry=RealtimeTelemetry(
                        source_modality="voice",
                        speaking_duration_seconds=20.0,
                        response_latency_ms=700,
                        pause_count=1,
                    ),
                )
            ),
        )

        lp = await run_check(
            "learning-path/generate",
            learning_path.generate(
                LearningPathGenerateRequest(
                    request_id="smoke-lp-gen",
                    target_role="Backend Developer",
                    experience_level="entry",
                    dimension_scores={"situation": 80.0, "task": 75.0, "action": 45.0, "result": 35.0},
                    recurring_mistakes=["VAGUE_OR_UNMEASURED_RESULT"],
                    max_modules=2,
                    questions_per_module=3,
                    redact_answer_keys=True,
                )
            ),
        )

        if lp is not None and lp.modules and lp.answer_key_token:
            mod = lp.modules[0]
            subs = [
                TestAnswerSubmission(
                    item_id=item.item_id,
                    selected_option_id="B" if item.test_type != "star_scenario" else None,
                    answer_text=_SAMPLE_TRANSCRIPT if item.test_type == "star_scenario" else None,
                )
                for item in mod.test_items
            ]
            await run_check(
                "learning-path/grade-test",
                learning_path.grade_test(
                    LearningPathGradeRequest(
                        request_id="smoke-lp-grade",
                        path_id=lp.path_id,
                        module_id=mod.module_id,
                        answer_key_token=lp.answer_key_token,
                        items=mod.test_items,
                        submissions=subs,
                    )
                ),
            )
        else:
            failures += 1
            print("[FAIL] learning-path/grade-test skipped (generate failed or missing token)")
    finally:
        await close_shared_http_clients()

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_smoke()))
