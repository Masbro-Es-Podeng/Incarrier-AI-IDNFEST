"""Services for Review, Ringkasan (Summary), Instructor/Mistakes, and Tracking."""

from collections import Counter
from datetime import datetime, timezone
import json
import re
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import LLMClient, LLMError
from app.schemas.coaching import (
    CoachingSource,
    DimensionProgressItem,
    DimensionReviewItem,
    FeatureMetadata,
    InstructorRequest,
    InstructorResponse,
    MasteryLevel,
    MistakeItem,
    ReadinessLevel,
    RealtimeDataProvenance,
    RecurringMistakeItem,
    ReviewRequest,
    ReviewResponse,
    SummaryMetrics,
    SummaryRequest,
    SummaryResponse,
    TrackingAnalyzeRequest,
    TrackingAnalyzeResponse,
    TrackingScoreSummary,
    TrackingTimelinePoint,
    TrendLabel,
    TurnDataInput,
)
from app.schemas.evidence import (
    DimensionResult,
    DimensionStatus,
    EvidenceExtractRequest,
    EvidenceExtractResponse,
)
from app.schemas.rubric import RubricDimensionName, STARRubric
from app.schemas.scoring import ScoringResult
from app.services.content_loader import find_question, load_rubric
from app.services.extractor import STARExtractorService
from app.services.interview_evaluator import QuestionResolutionError
from app.services.json_parser import parse_json_model
from app.services.prompt_builder import build_coaching_prompt
from app.services.quote_validator import normalize_for_match
from app.services.scorer import score_star_evidence
from app.services.status_classifier import is_team_only_contribution

logger = setup_logging()

_FILLER_RE = re.compile(
    r"\b(?:eee+|emm+|hmm+|anu|ehh+|umm+|uhh+)\b",
    flags=re.IGNORECASE,
)
_DOUBLE_QUOTED_RE = re.compile(r'"([^"\n]{15,})"')
_FORBIDDEN_CLAIM_RE = re.compile(
    r"\b(?:"
    r"dijamin\s+lolos|pasti\s+diterima|merupakan\s+penilaian\s+hr\s+resmi|"
    r"guaranteed\s+hired|guaranteed\s+to\s+pass|official\s+hr\s+assessment"
    r")\b",
    flags=re.IGNORECASE,
)
_FAKE_NUMERIC_SCORE_RE = re.compile(
    r"\b(?:"
    r"skor\s*(?:akhir|total)?\s*(?:anda|kamu)?\s*(?:adalah|sebesar|yaitu)?\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:/\s*(?:4|100)|persen|%)|"
    r"overall\s+score\s*(?:is|of)?\s*[:=]?\s*\d+(?:[.,]\d+)?\s*(?:/\s*(?:4|100)|%)"
    r")\b",
    flags=re.IGNORECASE,
)
_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
_DIM_ORDER = {
    "situation": 0,
    "task": 1,
    "action": 2,
    "result": 3,
    "relevance": 4,
    "communication_clarity": 5,
    "delivery": 6,
    "transcript": 7,
}
_MISTAKE_TO_DIMENSION = {
    "TEAM_ONLY_CONTRIBUTION": "action",
    "VAGUE_OR_UNMEASURED_RESULT": "result",
    "OFF_TOPIC_OR_LOW_RELEVANCE": "relevance",
    "WEAK_STRUCTURE_CLARITY": "communication_clarity",
    "MISSING_STAR_DIMENSION": "action",
    "TOO_SHORT_OR_INCOMPLETE": "action",
}
_COACHING_SYSTEM_PROMPT = (
    "You are Rina, an AI interview coach and instructor for INKARIER. "
    "Use only grounded factual data provided. Never invent quotes or scores. "
    "Output valid JSON only."
)


class _RawReviewNarrative(BaseModel):
    review_narrative: str = Field(..., min_length=1, max_length=1500)
    strengths: list[str] = Field(default_factory=list, max_length=6)
    improvement_areas: list[str] = Field(default_factory=list, max_length=6)
    actionable_checklist: list[str] = Field(default_factory=list, max_length=6)


class _RawSummaryNarrative(BaseModel):
    executive_summary: str = Field(..., min_length=1, max_length=1500)
    key_points: list[str] = Field(default_factory=list, max_length=8)
    top_gaps: list[str] = Field(default_factory=list, max_length=6)
    next_focus: str = Field(..., min_length=1, max_length=500)


class _RawInstructorNarrative(BaseModel):
    instructor_guidance: str = Field(..., min_length=1, max_length=1500)
    step_by_step_fix: list[str] = Field(default_factory=list, max_length=6)
    practice_drill: str = Field(..., min_length=1, max_length=600)


def is_english(language: str) -> bool:
    """Return True if language tag selects English."""
    return language.strip().lower().startswith("en")


def normalize_dimension_key(key: str) -> str:
    """Canonicalize dimension aliases into lowercase rubric dimension keys."""
    lowered = key.strip().lower()
    if lowered in {"clarity", "communication_clarity", "komunikasi"}:
        return "communication_clarity"
    return lowered


def validate_coaching_output(
    texts: list[str],
    overall_score: float | None,
    verified_quotes: list[str],
) -> list[str]:
    """Validate LLM coaching text against guarantee claims, fake scores, and ungrounded quotes.

    Returns a list of violation messages; an empty list means valid.
    """
    violations: list[str] = []
    combined_text = " ".join(t for t in texts if t)

    if _FORBIDDEN_CLAIM_RE.search(combined_text):
        violations.append(
            "Coaching output contained forbidden guarantee or official HR assessment claim."
        )

    if overall_score is None and _FAKE_NUMERIC_SCORE_RE.search(combined_text):
        violations.append(
            "Coaching output stated a numeric overall score when overall_score is null."
        )

    normalized_verified = [normalize_for_match(q) for q in verified_quotes if q]
    for quoted_segment in _DOUBLE_QUOTED_RE.findall(combined_text):
        norm_seg = normalize_for_match(quoted_segment)
        if not any(norm_seg in vq or vq in norm_seg for vq in normalized_verified):
            violations.append(
                "Coaching output cited a double-quoted snippet not present in verified quotes."
            )
            break

    return violations


def detect_filler_words(transcript: str) -> tuple[int, list[str], float]:
    """Detect conservative filler-word occurrences from actual transcript text."""
    matches = [m.group(0).casefold() for m in _FILLER_RE.finditer(transcript)]
    word_count = len(transcript.split())
    count = len(matches)
    unique_sorted = sorted(set(matches))
    ratio = round((count / word_count) * 100.0, 2) if word_count > 0 else 0.0
    return count, unique_sorted, ratio


def count_quote_verification(extraction: EvidenceExtractResponse) -> tuple[int, int]:
    """Count (verified_quotes, unverified_quotes_discarded) across S/T/A/R dimensions."""
    verified = 0
    unverified = 0
    for dim_name in ("situation", "task", "action", "result"):
        dim_obj: DimensionResult = getattr(extraction.dimensions, dim_name)
        for item in dim_obj.evidence:
            if item.verified:
                verified += 1
            else:
                unverified += 1
    return verified, unverified


def detect_mistakes(
    extraction: EvidenceExtractResponse,
    scoring: ScoringResult,
    transcript: str,
    rubric: STARRubric,
    language: str = "id",
) -> list[MistakeItem]:
    """Deterministically diagnose answer mistakes from verified evidence and rubric scores."""
    en = is_english(language)
    mistakes: list[MistakeItem] = []
    min_words = rubric.insufficient_evidence_policy.min_transcript_words
    word_count = len(transcript.split())

    if word_count < min_words:
        mistakes.append(
            MistakeItem(
                code="TOO_SHORT_OR_INCOMPLETE",
                dimension="transcript",
                severity="high",
                title=(
                    "Answer is too short for full evaluation"
                    if en
                    else "Jawaban terlalu singkat untuk dievaluasi penuh"
                ),
                explanation=(
                    f"Transcript contains only {word_count} words (minimum {min_words} words required)."
                    if en
                    else (
                        f"Transkrip baru berisi {word_count} kata (minimal {min_words} kata "
                        "sesuai kebijakan kecukupan bukti)."
                    )
                ),
                evidence_excerpt=transcript.strip()[:120] or None,
                correction_instruction=(
                    "Describe at least one real experience with brief context, your personal role, concrete action, and outcome."
                    if en
                    else (
                        "Ceritakan minimal satu pengalaman nyata dengan konteks singkat, "
                        "peran pribadi, tindakan konkret, dan hasil akhir."
                    )
                ),
                before_after_template=(
                    "During [your real context/problem], my role was [your personal task]. "
                    "I performed [your specific actions], which resulted in [your actual outcome]."
                    if en
                    else (
                        "Saat [sebutkan konteks/masalah nyata], peran saya adalah [sebutkan tugas pribadi]. "
                        "Saya melakukan [sebutkan langkah pribadi Anda], sehingga hasilnya [sebutkan dampak nyata Anda]."
                    )
                ),
            )
        )

    for dim_name in ("situation", "task", "action", "result"):
        dim_result: DimensionResult = getattr(extraction.dimensions, dim_name)
        dim_score = scoring.dimensions[RubricDimensionName(dim_name)]
        verified_items = [item for item in dim_result.evidence if item.verified]
        excerpt = verified_items[0].quote if verified_items else None

        if dim_name in {"task", "action"} and is_team_only_contribution(verified_items):
            mistakes.append(
                MistakeItem(
                    code="TEAM_ONLY_CONTRIBUTION",
                    dimension=dim_name,
                    severity="high",
                    title=(
                        f"Personal contribution in {dim_name.title()} is hidden behind team pronouns"
                        if en
                        else f"Kontribusi personal pada {dim_name.title()} masih tertutup kata 'kami/kita'"
                    ),
                    explanation=(
                        "Verified quotes only describe team activity without separating the responsibility or steps you handled personally."
                        if en
                        else (
                            "Kutipan terverifikasi hanya menjelaskan aktivitas tim tanpa memisahkan "
                            "tanggung jawab atau langkah yang Anda kerjakan sendiri."
                        )
                    ),
                    evidence_excerpt=excerpt,
                    correction_instruction=(
                        "Switch team pronouns ('we/us') to 'I' for the specific responsibilities and actions you executed directly."
                        if en
                        else (
                            "Ubah subjek kalimat dari 'kami/kita' menjadi 'saya' untuk bagian "
                            "yang benar-benar Anda tangani secara langsung."
                        )
                    ),
                    before_after_template=(
                        "Before: 'We worked on [team task].'\n"
                        "After: 'In the team, my role was [your personal role] and I directly completed [your specific action].'"
                        if en
                        else (
                            "Sebelum: 'Kami mengerjakan [tugas tim].'\n"
                            "Sesudah: 'Di dalam tim, peran saya adalah [sebutkan peran pribadi Anda] "
                            "dan saya langsung mengerjakan [sebutkan langkah pribadi Anda].'"
                        )
                    ),
                )
            )
        elif (
            dim_result.status in {DimensionStatus.INSUFFICIENT_EVIDENCE, DimensionStatus.INVALID}
            or dim_score.score == 0
        ):
            severity = "high" if dim_name in {"action", "result"} else "medium"
            mistakes.append(
                MistakeItem(
                    code="MISSING_STAR_DIMENSION",
                    dimension=dim_name,
                    severity=severity,
                    title=(
                        f"{dim_name.title()} dimension lacks verified evidence"
                        if en
                        else f"Dimensi {dim_name.title()} belum memiliki bukti terverifikasi"
                    ),
                    explanation=(
                        f"No sufficient verified quote was found for the {dim_name} dimension."
                        if en
                        else f"Tidak ditemukan kutipan terverifikasi yang cukup untuk dimensi {dim_name}."
                    ),
                    evidence_excerpt=None,
                    correction_instruction=(
                        f"Add 1–2 concrete sentences explaining the {dim_name} element from your real experience."
                        if en
                        else f"Tambahkan 1–2 kalimat spesifik untuk menjelaskan unsur {dim_name} dari pengalaman nyata Anda."
                    ),
                    before_after_template=(
                        f"[{dim_name.upper()}]: [insert your real {dim_name} details here]."
                        if en
                        else f"[{dim_name.upper()}]: [sebutkan detail {dim_name} nyata Anda di sini]."
                    ),
                )
            )
        elif dim_name == "result" and dim_score.score in {1, 2}:
            mistakes.append(
                MistakeItem(
                    code="VAGUE_OR_UNMEASURED_RESULT",
                    dimension="result",
                    severity="medium",
                    title=(
                        "Final outcome is still too vague"
                        if en
                        else "Hasil akhir masih terlalu umum"
                    ),
                    explanation=(
                        "Result is mentioned, but the concrete impact or measurable outcome is not yet clear."
                        if en
                        else (
                            "Dimensi Result sudah disinggung, tetapi dampak perubahan atau ukuran "
                            "hasilnya belum dijelaskan secara spesifik."
                        )
                    ),
                    evidence_excerpt=excerpt,
                    correction_instruction=(
                        "State what improved, finished, or what you genuinely learned after your action."
                        if en
                        else (
                            "Sebutkan kondisi setelah tindakan dilakukan: apa yang membaik, selesai, "
                            "atau pembelajaran nyata yang Anda peroleh."
                        )
                    ),
                    before_after_template=(
                        "After that action, [state the real impact or change] (add real numbers if available)."
                        if en
                        else (
                            "Sesudah langkah tersebut, [sebutkan dampak nyata atau perubahan kondisi] "
                            "(tambahkan angka jika memang ada di pengalaman asli Anda)."
                        )
                    ),
                )
            )

    rel_score = scoring.dimensions[RubricDimensionName.RELEVANCE]
    if rel_score.score <= 1:
        mistakes.append(
            MistakeItem(
                code="OFF_TOPIC_OR_LOW_RELEVANCE",
                dimension="relevance",
                severity="high",
                title=(
                    "Answer does not directly address the question"
                    if en
                    else "Jawaban belum langsung menjawab inti pertanyaan"
                ),
                explanation=rel_score.rationale,
                evidence_excerpt=transcript.strip()[:120] or None,
                correction_instruction=(
                    "Re-read the question keywords and choose an experience that directly demonstrates the target competency."
                    if en
                    else (
                        "Baca ulang kata kunci pertanyaan lalu pilih pengalaman yang paling langsung "
                        "membuktikan kompetensi yang ditanyakan."
                    )
                ),
                before_after_template=(
                    "To address [question topic], I chose [your real experience] because it shows [your personal action]."
                    if en
                    else (
                        "Untuk menjawab pertanyaan tentang [topik pertanyaan], saya memilih pengalaman "
                        "[nama pengalaman nyata] karena menunjukkan [langkah pribadi Anda]."
                    )
                ),
            )
        )

    clarity_score = scoring.dimensions[RubricDimensionName.COMMUNICATION_CLARITY]
    if clarity_score.score <= 2 and word_count >= min_words:
        mistakes.append(
            MistakeItem(
                code="WEAK_STRUCTURE_CLARITY",
                dimension="communication_clarity",
                severity="medium",
                title=(
                    "STAR flow is not well structured"
                    if en
                    else "Alur penyampaian STAR belum runtut"
                ),
                explanation=clarity_score.rationale,
                evidence_excerpt=None,
                correction_instruction=(
                    "Organize your answer in order: Situation -> Task -> Action -> Result so the interviewer can follow easily."
                    if en
                    else (
                        "Susun jawaban berurutan dari Situation -> Task -> Action -> Result "
                        "agar pewawancara mudah mengikuti inti cerita."
                    )
                ),
                before_after_template=(
                    "[S] [brief context] -> [T] [personal task] -> [A] [your concrete steps] -> [R] [your real outcome]."
                    if en
                    else (
                        "[S] [konteks singkat] -> [T] [tugas pribadi] -> "
                        "[A] [langkah konkret Anda] -> [R] [hasil nyata Anda]."
                    )
                ),
            )
        )

    filler_count, filler_found, filler_ratio = detect_filler_words(transcript)
    if filler_count >= 4 or filler_ratio >= 8.0:
        mistakes.append(
            MistakeItem(
                code="EXCESSIVE_FILLER_WORDS",
                dimension="delivery",
                severity="low",
                title=(
                    "Frequent filler words detected"
                    if en
                    else "Penggunaan kata jeda (filler words) cukup sering"
                ),
                explanation=(
                    f"Detected {filler_count} filler words ({', '.join(filler_found)}), "
                    f"representing {filler_ratio}% of total words."
                    if en
                    else (
                        f"Terdeteksi {filler_count} kata jeda ({', '.join(filler_found)}), "
                        f"setara {filler_ratio}% dari total kata transkrip."
                    )
                ),
                evidence_excerpt=", ".join(filler_found),
                correction_instruction=(
                    "Practice a silent 1–2 second pause before starting a new sentence instead of filler words."
                    if en
                    else (
                        "Latih jeda diam 1–2 detik sebelum kalimat baru alih-alih mengisi jeda dengan filler words."
                    )
                ),
                before_after_template=(
                    "Replace '[filler] so I...' with a brief pause, then directly state: '[your factual experience]'."
                    if en
                    else (
                        "Ganti '[filler] saya waktu itu...' menjadi jeda singkat lalu langsung: "
                        "'[sebutkan fakta pengalaman Anda]'."
                    )
                ),
            )
        )

    mistakes.sort(
        key=lambda m: (_SEVERITY_ORDER.get(m.severity, 9), _DIM_ORDER.get(m.dimension, 9))
    )
    return mistakes


def build_answer_structure_template(
    extraction: EvidenceExtractResponse, language: str = "id"
) -> str:
    """Build an honest STAR structure template preserving verified quotes verbatim."""
    en = is_english(language)
    prompts = (
        {
            "situation": "[complete the real context or problem you faced]",
            "task": "[complete your personal role or target]",
            "action": "[complete the concrete steps you took personally]",
            "result": "[complete the actual outcome or lesson learned]",
        }
        if en
        else {
            "situation": "[lengkapi konteks/masalah nyata yang dihadapi]",
            "task": "[lengkapi peran atau target pribadi Anda]",
            "action": "[lengkapi langkah konkret yang Anda lakukan sendiri]",
            "result": "[lengkapi dampak akhir atau pembelajaran nyata Anda]",
        }
    )
    lbl_ok = "Verified" if en else "Terverifikasi"
    lbl_part = "Needs detail" if en else "Perlu dilengkapi"
    lbl_miss = "Missing" if en else "Belum ada"
    lines: list[str] = []
    for dim_name in ("situation", "task", "action", "result"):
        tag = dim_name[0].upper()
        dim_obj: DimensionResult = getattr(extraction.dimensions, dim_name)
        verified = [item.quote for item in dim_obj.evidence if item.verified]
        if dim_obj.status == DimensionStatus.SUPPORTED and verified:
            lines.append(f'[{tag}] ({lbl_ok}): "{verified[0]}"')
        elif verified:
            lines.append(
                f'[{tag}] ({lbl_part}): "{verified[0]}" + {prompts[dim_name]}'
            )
        else:
            lines.append(f"[{tag}] ({lbl_miss}): {prompts[dim_name]}")
    return "\n".join(lines)


def _to_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes to UTC so chronological sorting never fails."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _classify_trend(values: list[float]) -> TrendLabel:
    """Determine trend label from chronological numeric scores."""
    if len(values) < 2:
        return "insufficient_data"
    delta = values[-1] - values[0]
    if delta >= 5.0:
        return "improving"
    if delta <= -5.0:
        return "declining"
    return "stable"


def _classify_mastery(avg_score: float) -> MasteryLevel:
    """Classify dimension mastery from 0-100 average score."""
    if avg_score < 40.0:
        return "beginner"
    if avg_score < 60.0:
        return "developing"
    if avg_score < 80.0:
        return "proficient"
    return "strong"


def _classify_readiness(scored_values: list[float]) -> ReadinessLevel:
    """Classify interview readiness strictly from actual scored records."""
    if not scored_values:
        return "insufficient_data"
    latest = scored_values[-1]
    avg = sum(scored_values) / len(scored_values)
    reference = (0.6 * latest) + (0.4 * avg)
    if reference < 50.0:
        return "not_ready"
    if reference < 65.0:
        return "building_foundation"
    if reference < 80.0:
        return "almost_ready"
    return "interview_ready"


def _score_to_rating_label(score_100: float | None, language: str = "id") -> str:
    en = is_english(language)
    if score_100 is None:
        return "Insufficient evidence" if en else "Belum cukup bukti"
    if score_100 >= 80.0:
        return "Strong" if en else "Kuat"
    if score_100 >= 65.0:
        return "Fairly Good" if en else "Cukup Baik"
    if score_100 >= 40.0:
        return "Needs Improvement" if en else "Perlu Ditingkatkan"
    return "Weak" if en else "Lemah"


def analyze_tracking(request: TrackingAnalyzeRequest) -> TrackingAnalyzeResponse:
    """Compute longitudinal progress tracking deterministically from real records."""
    en = is_english(request.language)
    ordered = sorted(request.records, key=lambda r: _to_utc(r.recorded_at))
    total_records = len(ordered)
    scored_values = [float(r.overall_score) for r in ordered if r.overall_score is not None]
    insufficient_records = sum(
        1
        for r in ordered
        if r.evaluation_status == "INSUFFICIENT_EVIDENCE" or r.overall_score is None
    )

    if scored_values:
        latest = round(scored_values[-1], 1)
        earliest = round(scored_values[0], 1)
        avg = round(sum(scored_values) / len(scored_values), 1)
        best = round(max(scored_values), 1)
        lowest = round(min(scored_values), 1)
        delta_from_start = (
            round(scored_values[-1] - scored_values[0], 1)
            if len(scored_values) >= 2
            else None
        )
        recent_vs_prev = (
            round(scored_values[-1] - scored_values[-2], 1)
            if len(scored_values) >= 2
            else None
        )
    else:
        latest = earliest = avg = best = lowest = delta_from_start = recent_vs_prev = None

    score_summary = TrackingScoreSummary(
        latest_score=latest,
        earliest_score=earliest,
        average_score=avg,
        best_score=best,
        lowest_score=lowest,
        delta_from_start=delta_from_start,
        recent_vs_previous_delta=recent_vs_prev,
    )
    overall_trend = _classify_trend(scored_values)

    dim_series: dict[str, list[float]] = {}
    for rec in ordered:
        for raw_dim, raw_val in rec.dimension_scores.items():
            if raw_val is None:
                continue
            canon = normalize_dimension_key(raw_dim)
            dim_series.setdefault(canon, []).append(float(raw_val))

    dimension_progress: list[DimensionProgressItem] = []
    for dim, vals in sorted(dim_series.items(), key=lambda kv: _DIM_ORDER.get(kv[0], 99)):
        dim_avg = round(sum(vals) / len(vals), 1)
        dim_latest = round(vals[-1], 1)
        dim_delta = round(vals[-1] - vals[0], 1) if len(vals) >= 2 else None
        dimension_progress.append(
            DimensionProgressItem(
                dimension=dim,
                attempts=len(vals),
                average_score=dim_avg,
                latest_score=dim_latest,
                delta=dim_delta,
                mastery_level=_classify_mastery(dim_avg),
                trend=_classify_trend(vals),
            )
        )

    strongest = [
        item.dimension
        for item in sorted(dimension_progress, key=lambda d: d.average_score, reverse=True)
        if item.average_score >= 60.0
    ][:3]
    weakest_items = sorted(dimension_progress, key=lambda d: d.average_score)
    weakest = [
        item.dimension for item in weakest_items if item.average_score < 70.0
    ][:3]
    if not weakest and weakest_items:
        weakest = [weakest_items[0].dimension]

    mistake_counts: Counter[str] = Counter()
    for rec in ordered:
        for code in set(rec.mistake_codes):
            mistake_counts[code] += 1

    midpoint = max(1, total_records // 2)
    recent_half_codes = {
        code for rec in ordered[midpoint:] for code in rec.mistake_codes
    }
    latest_codes = set(ordered[-1].mistake_codes)

    recurring_mistakes: list[RecurringMistakeItem] = []
    for code, occ in mistake_counts.most_common():
        pct = round((occ / total_records) * 100.0, 1)
        if occ >= 2 and code in recent_half_codes and code in latest_codes:
            status = "persistent"
        elif occ >= 2 and code not in latest_codes:
            status = "improving"
        else:
            status = "occasional"
        recurring_mistakes.append(
            RecurringMistakeItem(
                code=code,
                occurrences=occ,
                percentage_of_records=pct,
                status=status,
            )
        )

    focus_dims: list[str] = list(weakest)
    for m in recurring_mistakes:
        if m.status == "persistent":
            mapped = _MISTAKE_TO_DIMENSION.get(m.code)
            if mapped and mapped not in focus_dims:
                focus_dims.append(mapped)

    readiness = _classify_readiness(scored_values)
    timeline = [
        TrackingTimelinePoint(
            record_id=rec.record_id,
            recorded_at=rec.recorded_at,
            record_type=rec.record_type,
            overall_score=rec.overall_score,
            evaluation_status=rec.evaluation_status,
        )
        for rec in ordered
    ]

    insights: list[str] = []
    if scored_values:
        insights.append(
            (
                f"Across {len(scored_values)} scored records, your average score is {avg} with latest score {latest}."
                if en
                else f"Dari {len(scored_values)} rekaman bernilai, skor rata-rata Anda {avg} dengan skor terbaru {latest}."
            )
        )
        if delta_from_start is not None:
            if en:
                direction = "up" if delta_from_start > 0 else "down" if delta_from_start < 0 else "flat"
                insights.append(
                    f"Overall score trend is {direction} ({delta_from_start:+.1f} points vs first record)."
                )
            else:
                direction = "naik" if delta_from_start > 0 else "turun" if delta_from_start < 0 else "stabil"
                insights.append(
                    f"Tren skor keseluruhan {direction} ({delta_from_start:+.1f} poin dibanding rekaman pertama)."
                )
    else:
        insights.append(
            "No scored records yet; complete one session with sufficient STAR evidence to start tracking trends."
            if en
            else "Belum ada rekaman dengan skor valid; selesaikan satu sesi dengan bukti STAR cukup untuk mulai melacak tren."
        )
    if weakest:
        insights.append(
            f"Priority dimensions to improve: {', '.join(weakest)}."
            if en
            else f"Dimensi prioritas untuk ditingkatkan: {', '.join(weakest)}."
        )
    persistent_codes = [m.code for m in recurring_mistakes if m.status == "persistent"]
    if persistent_codes:
        insights.append(
            f"Persistent recurring mistakes: {', '.join(persistent_codes)}."
            if en
            else f"Kesalahan yang masih berulang: {', '.join(persistent_codes)}."
        )

    now_utc = datetime.now(timezone.utc)
    return TrackingAnalyzeResponse(
        request_id=request.request_id,
        user_id=request.user_id,
        target_role=request.target_role,
        total_records=total_records,
        scored_records=len(scored_values),
        insufficient_records=insufficient_records,
        trend=overall_trend,
        score_summary=score_summary,
        dimension_progress=dimension_progress,
        strongest_dimensions=strongest,
        weakest_dimensions=weakest,
        recurring_mistakes=recurring_mistakes,
        readiness_level=readiness,
        recommended_focus_dimensions=focus_dims[:4],
        timeline=timeline,
        insights=insights,
        data_provenance=RealtimeDataProvenance(
            evaluated_at=now_utc,
            captured_at=ordered[-1].recorded_at,
            is_final=True,
            records_processed=total_records,
            verified_quotes_count=0,
            unverified_quotes_discarded=0,
            grounded_only=True,
        ),
    )


class CoachingService:
    """Executes Review, Ringkasan (Summary), and Instructor/Mistakes AI features."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._extractor = STARExtractorService(llm_client=llm_client, settings=settings)

    def _metadata(self, rubric_version: str, prompt_version: str) -> FeatureMetadata:
        return FeatureMetadata(
            model=self._llm_client.model_name,
            prompt_version=prompt_version,
            rubric_version=rubric_version,
            extractor_version=self._settings.extractor_version,
        )

    async def _evaluate_single_transcript(
        self,
        *,
        request_id: str | None,
        question_id: str | None,
        question: str | None,
        transcript: str,
        language: str,
    ) -> tuple[EvidenceExtractResponse, ScoringResult, STARRubric, list[MistakeItem]]:
        question_item = find_question(
            question_id=question_id,
            bank_version=self._settings.question_bank_version,
        )
        question_text = question or (
            question_item.question if question_item is not None else None
        )
        if not question_text:
            raise QuestionResolutionError(
                f"Question text missing and question_id '{question_id}' was not found."
            )

        extraction = await self._extractor.extract(
            EvidenceExtractRequest(
                request_id=request_id,
                question_id=question_id,
                question=question_text,
                language=language,
                transcript=transcript,
            )
        )
        rubric_version = (
            question_item.rubric_version
            if question_item is not None
            else self._settings.rubric_version
        )
        rubric = load_rubric(rubric_version)
        scoring = score_star_evidence(
            extraction=extraction,
            question_text=question_text,
            transcript=transcript,
            rubric=rubric,
            question_item=question_item,
        )
        mistakes = detect_mistakes(
            extraction, scoring, transcript, rubric, language=language
        )
        return extraction, scoring, rubric, mistakes

    async def _collect_turn_aggregates(
        self,
        *,
        request_id: str | None,
        question_id: str | None,
        question: str | None,
        transcript: str | None,
        turns: list[TurnDataInput],
        language: str,
    ) -> dict[str, Any]:
        """Collect grounded evaluation aggregates for single transcript or multi-turn input."""
        en = is_english(language)
        rubric = load_rubric(self._settings.rubric_version)
        scores: list[float] = []
        dim_buckets: dict[str, list[float]] = {}
        dim_quotes: dict[str, list[str]] = {}
        dim_statuses: dict[str, list[str]] = {}
        verified_highlights: list[str] = []
        all_mistakes: list[MistakeItem] = []
        insufficient_turns = 0
        verified_count = 0
        unverified_count = 0
        limitations: list[str] = [
            "AI-based interview practice simulation, not an official HR assessment."
            if en
            else "Simulasi latihan berbasis AI untuk persiapan interview, bukan penilaian HR resmi."
        ]

        if not turns and transcript:
            extraction, scoring, rubric, mistakes = await self._evaluate_single_transcript(
                request_id=request_id,
                question_id=question_id,
                question=question,
                transcript=transcript,
                language=language,
            )
            verified_count, unverified_count = count_quote_verification(extraction)
            all_mistakes.extend(mistakes)
            limitations.extend(scoring.insufficient_reasons)

            if scoring.overall_percentage is not None:
                scores.append(scoring.overall_percentage)
            else:
                insufficient_turns = 1

            for dim_enum, detail in scoring.dimensions.items():
                key = dim_enum.value
                pct = round((detail.score / 4.0) * 100.0, 1)
                dim_buckets.setdefault(key, []).append(pct)
                if detail.verified_quotes:
                    dim_quotes.setdefault(key, []).extend(detail.verified_quotes)
                    for q in detail.verified_quotes:
                        if q not in verified_highlights:
                            verified_highlights.append(q)
                if detail.evidence_status is not None:
                    dim_statuses.setdefault(key, []).append(detail.evidence_status.value)
                else:
                    dim_statuses.setdefault(key, []).append("SCORED")
            total_turns = 1
        else:
            total_turns = len(turns)
            for turn in turns:
                if (
                    turn.overall_score is None
                    and turn.transcript
                    and turn.transcript.strip()
                    and (turn.question or turn.question_id)
                ):
                    extraction, scoring, rubric, mistakes = await self._evaluate_single_transcript(
                        request_id=request_id,
                        question_id=turn.question_id,
                        question=turn.question,
                        transcript=turn.transcript,
                        language=language,
                    )
                    v_c, u_c = count_quote_verification(extraction)
                    verified_count += v_c
                    unverified_count += u_c
                    all_mistakes.extend(mistakes)
                    limitations.extend(scoring.insufficient_reasons)

                    if scoring.overall_percentage is not None:
                        scores.append(scoring.overall_percentage)
                    else:
                        insufficient_turns += 1

                    for dim_enum, detail in scoring.dimensions.items():
                        key = dim_enum.value
                        pct = round((detail.score / 4.0) * 100.0, 1)
                        dim_buckets.setdefault(key, []).append(pct)
                        if detail.verified_quotes:
                            dim_quotes.setdefault(key, []).extend(detail.verified_quotes)
                            for q in detail.verified_quotes:
                                if q not in verified_highlights:
                                    verified_highlights.append(q)
                        status_val = (
                            detail.evidence_status.value
                            if detail.evidence_status is not None
                            else "SCORED"
                        )
                        dim_statuses.setdefault(key, []).append(status_val)
                else:
                    if turn.overall_score is not None:
                        scores.append(float(turn.overall_score))
                    else:
                        insufficient_turns += 1
                    for raw_dim, val in turn.dimension_scores.items():
                        key = normalize_dimension_key(raw_dim)
                        dim_buckets.setdefault(key, []).append(float(val))
                    for q in turn.verified_quotes:
                        if q and q not in verified_highlights:
                            verified_highlights.append(q)
                            verified_count += 1

        avg_score = round(sum(scores) / len(scores), 1) if scores else None
        dim_reviews: list[DimensionReviewItem] = []
        dim_avgs: dict[str, float] = {}

        for key in sorted(dim_buckets.keys(), key=lambda d: _DIM_ORDER.get(d, 99)):
            vals = dim_buckets[key]
            d_avg = round(sum(vals) / len(vals), 1)
            dim_avgs[key] = d_avg
            d_0_4 = round((d_avg / 100.0) * 4.0, 2)
            quotes = list(dict.fromkeys(dim_quotes.get(key, [])))
            status_str = (
                dim_statuses[key][-1]
                if key in dim_statuses and dim_statuses[key]
                else "SCORED"
            )
            rating_label = _score_to_rating_label(d_avg, language=language)
            dim_reviews.append(
                DimensionReviewItem(
                    dimension=key,
                    score_0_to_4=d_0_4,
                    score_0_to_100=d_avg,
                    status=status_str,
                    rating_label=rating_label,
                    verified_quotes=quotes[:3],
                    comment=(
                        f"Average score for {key} is {d_avg}/100 ({rating_label})."
                        if en
                        else f"Rata-rata dimensi {key} berada di {d_avg}/100 ({rating_label})."
                    ),
                )
            )

        strongest_dim = (
            max(dim_avgs.items(), key=lambda kv: kv[1])[0] if dim_avgs else None
        )
        weakest_dim = (
            min(dim_avgs.items(), key=lambda kv: kv[1])[0] if dim_avgs else None
        )

        seen_m: set[tuple[str, str]] = set()
        dedup_mistakes: list[MistakeItem] = []
        for m in sorted(
            all_mistakes,
            key=lambda x: (_SEVERITY_ORDER.get(x.severity, 9), _DIM_ORDER.get(x.dimension, 9)),
        ):
            sig = (m.code, m.dimension)
            if sig not in seen_m:
                seen_m.add(sig)
                dedup_mistakes.append(m)

        return {
            "rubric": rubric,
            "total_turns": total_turns,
            "scored_turns": len(scores),
            "insufficient_turns": insufficient_turns,
            "average_score": avg_score,
            "dimension_reviews": dim_reviews,
            "dim_avgs": dim_avgs,
            "strongest_dimension": strongest_dim,
            "weakest_dimension": weakest_dim,
            "verified_highlights": verified_highlights[:6],
            "all_verified_quotes": verified_highlights,
            "mistakes": dedup_mistakes,
            "verified_count": verified_count,
            "unverified_count": unverified_count,
            "limitations": list(dict.fromkeys(limitations)),
        }

    async def review(self, request: ReviewRequest) -> ReviewResponse:
        """Generate grounded, validated Review for one answer or full session."""
        en = is_english(request.language)
        agg = await self._collect_turn_aggregates(
            request_id=request.request_id,
            question_id=request.question_id,
            question=request.question,
            transcript=request.transcript,
            turns=request.turns,
            language=request.language,
        )
        avg_score: float | None = agg["average_score"]
        mistakes: list[MistakeItem] = agg["mistakes"]
        has_high_mistake = any(m.severity == "high" for m in mistakes)

        if avg_score is None:
            verdict = "INSUFFICIENT_EVIDENCE"
        elif avg_score >= 75.0 and not has_high_mistake:
            verdict = "READY"
        else:
            verdict = "NEEDS_IMPROVEMENT"

        grounded_payload = {
            "verdict": verdict,
            "overall_score": avg_score,
            "total_turns": agg["total_turns"],
            "scored_turns": agg["scored_turns"],
            "insufficient_turns": agg["insufficient_turns"],
            "strongest_dimension": agg["strongest_dimension"],
            "weakest_dimension": agg["weakest_dimension"],
            "verified_highlights": agg["verified_highlights"],
            "detected_mistakes": [m.title for m in mistakes[:5]],
        }
        prompt = build_coaching_prompt(
            mode="review",
            language=request.language,
            target_role=request.target_role,
            style="detailed",
            user_question="",
            grounded_data_json=json.dumps(grounded_payload, ensure_ascii=False),
            prompt_version=self._settings.coaching_prompt_version,
        )

        source: CoachingSource = "deterministic_fallback"
        validation_warnings: list[str] = []
        narrative = None
        try:
            raw = await self._llm_client.generate_json(
                prompt=prompt, system_prompt=_COACHING_SYSTEM_PROMPT
            )
            candidate = parse_json_model(raw, _RawReviewNarrative)
            violations = validate_coaching_output(
                texts=[
                    candidate.review_narrative,
                    *candidate.strengths,
                    *candidate.improvement_areas,
                    *candidate.actionable_checklist,
                ],
                overall_score=avg_score,
                verified_quotes=agg["all_verified_quotes"],
            )
            if violations:
                logger.warning(
                    "Review LLM output rejected by grounding guard request_id=%s count=%d",
                    request.request_id,
                    len(violations),
                )
                validation_warnings.extend(violations)
            else:
                narrative = candidate
                source = "llm_validated"
        except LLMError as exc:
            logger.warning(
                "Review LLM error (%s), using deterministic fallback request_id=%s",
                type(exc).__name__,
                request.request_id,
            )
            validation_warnings.append(f"LLM fallback triggered: {type(exc).__name__}")

        if narrative is not None:
            review_narrative = narrative.review_narrative
            strengths = narrative.strengths
            improvement_areas = narrative.improvement_areas
            checklist = narrative.actionable_checklist
        else:
            if avg_score is None:
                review_narrative = (
                    "Available evidence is not yet sufficient to compute a final review score. "
                    "Add a real situation, personal task, concrete action, and outcome."
                    if en
                    else (
                        "Bukti pengalaman yang tersedia belum cukup untuk menghasilkan skor review akhir. "
                        "Lengkapi jawaban dengan situasi, tugas pribadi, tindakan nyata, dan hasil akhir."
                    )
                )
            else:
                review_narrative = (
                    f"Review for {request.target_role} returned status {verdict} "
                    f"with an average score of {avg_score}/100 across {agg['scored_turns']} scored turn(s)."
                    if en
                    else (
                        f"Review untuk target peran {request.target_role} menghasilkan status {verdict} "
                        f"dengan skor rata-rata {avg_score}/100 dari {agg['scored_turns']} giliran bernilai."
                    )
                )
            strengths = (
                [
                    (
                        f'Verified evidence found: "{agg["verified_highlights"][0]}".'
                        if en
                        else f'Bukti terverifikasi ditemukan: "{agg["verified_highlights"][0]}".'
                    )
                ]
                if agg["verified_highlights"]
                else []
            )
            improvement_areas = (
                [m.title for m in mistakes[:3]]
                if mistakes
                else [
                    "Maintain consistent STAR completeness on upcoming questions."
                    if en
                    else "Pertahankan konsistensi kelengkapan struktur STAR pada pertanyaan berikutnya."
                ]
            )
            checklist = [
                m.correction_instruction for m in mistakes[:3]
            ] or [
                "Ensure every answer clearly states your personal role and final outcome."
                if en
                else "Pastikan setiap jawaban menyebut peran pribadi dan hasil akhir yang jelas."
            ]

        return ReviewResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            verdict=verdict,
            overall_score=avg_score,
            dimension_reviews=agg["dimension_reviews"],
            strengths=strengths,
            improvement_areas=improvement_areas,
            detected_mistakes=mistakes,
            actionable_checklist=checklist,
            review_narrative=review_narrative,
            source=source,
            limitations=agg["limitations"],
            validation_warnings=validation_warnings,
            data_provenance=RealtimeDataProvenance(
                evaluated_at=datetime.now(timezone.utc),
                is_final=True,
                records_processed=agg["total_turns"],
                verified_quotes_count=agg["verified_count"],
                unverified_quotes_discarded=agg["unverified_count"],
                grounded_only=True,
            ),
            metadata=self._metadata(
                agg["rubric"].rubric_version, self._settings.coaching_prompt_version
            ),
        )

    async def summarize(self, request: SummaryRequest) -> SummaryResponse:
        """Generate grounded, validated Ringkasan (Summary) in requested style."""
        en = is_english(request.language)
        agg = await self._collect_turn_aggregates(
            request_id=request.request_id,
            question_id=request.question_id,
            question=request.question,
            transcript=request.transcript,
            turns=request.turns,
            language=request.language,
        )
        metrics = SummaryMetrics(
            total_turns=agg["total_turns"],
            scored_turns=agg["scored_turns"],
            insufficient_turns=agg["insufficient_turns"],
            average_score=agg["average_score"],
            strongest_dimension=agg["strongest_dimension"],
            weakest_dimension=agg["weakest_dimension"],
        )
        mistakes: list[MistakeItem] = agg["mistakes"]

        grounded_payload = {
            "style": request.style,
            "metrics": metrics.model_dump(),
            "verified_highlights": agg["verified_highlights"],
            "top_gaps": [m.title for m in mistakes[:3]],
        }
        prompt = build_coaching_prompt(
            mode="summary",
            language=request.language,
            target_role=request.target_role,
            style=request.style,
            user_question="",
            grounded_data_json=json.dumps(grounded_payload, ensure_ascii=False),
            prompt_version=self._settings.coaching_prompt_version,
        )

        source: CoachingSource = "deterministic_fallback"
        validation_warnings: list[str] = []
        narrative = None
        try:
            raw = await self._llm_client.generate_json(
                prompt=prompt, system_prompt=_COACHING_SYSTEM_PROMPT
            )
            candidate = parse_json_model(raw, _RawSummaryNarrative)
            violations = validate_coaching_output(
                texts=[
                    candidate.executive_summary,
                    *candidate.key_points,
                    *candidate.top_gaps,
                    candidate.next_focus,
                ],
                overall_score=metrics.average_score,
                verified_quotes=agg["all_verified_quotes"],
            )
            if violations:
                logger.warning(
                    "Summary LLM output rejected by grounding guard request_id=%s count=%d",
                    request.request_id,
                    len(violations),
                )
                validation_warnings.extend(violations)
            else:
                narrative = candidate
                source = "llm_validated"
        except LLMError as exc:
            logger.warning(
                "Summary LLM error (%s), using deterministic fallback request_id=%s",
                type(exc).__name__,
                request.request_id,
            )
            validation_warnings.append(f"LLM fallback triggered: {type(exc).__name__}")

        if narrative is not None:
            executive_summary = narrative.executive_summary
            key_points = narrative.key_points
            top_gaps = narrative.top_gaps
            next_focus = narrative.next_focus
        else:
            score_label = (
                f"{metrics.average_score}/100"
                if metrics.average_score is not None
                else ("not yet available (insufficient evidence)" if en else "belum dapat dihitung (bukti belum cukup)")
            )
            if request.style == "bullet_points":
                executive_summary = (
                    (
                        f"- Total turns: {metrics.total_turns} ({metrics.scored_turns} scored)\n"
                        f"- Average score: {score_label}\n"
                        f"- Focus area: {metrics.weakest_dimension or 'STAR evidence completeness'}"
                    )
                    if en
                    else (
                        f"- Total giliran: {metrics.total_turns} ({metrics.scored_turns} bernilai)\n"
                        f"- Skor rata-rata: {score_label}\n"
                        f"- Fokus perbaikan: {metrics.weakest_dimension or 'kelengkapan bukti STAR'}"
                    )
                )
            elif request.style == "detailed":
                executive_summary = (
                    (
                        f"Detailed summary for {request.target_role}: across {metrics.total_turns} turn(s) "
                        f"({metrics.scored_turns} scored, {metrics.insufficient_turns} insufficient), "
                        f"average score is {score_label}. Strongest: {metrics.strongest_dimension or '-'}, "
                        f"weakest: {metrics.weakest_dimension or '-'}."
                    )
                    if en
                    else (
                        f"Ringkasan detail untuk peran {request.target_role}: dari {metrics.total_turns} "
                        f"giliran ({metrics.scored_turns} bernilai, {metrics.insufficient_turns} kurang bukti), "
                        f"skor rata-rata adalah {score_label}. Dimensi terkuat: "
                        f"{metrics.strongest_dimension or '-'}, dimensi terlemah: "
                        f"{metrics.weakest_dimension or '-'}."
                    )
                )
            else:
                executive_summary = (
                    f"Summary of {metrics.total_turns} turn(s) for {request.target_role}: average score {score_label}."
                    if en
                    else (
                        f"Ringkasan {metrics.total_turns} giliran untuk {request.target_role}: "
                        f"skor rata-rata {score_label}."
                    )
                )
            key_points = [
                f"{metrics.scored_turns} of {metrics.total_turns} turn(s) have a valid score."
                if en
                else f"{metrics.scored_turns} dari {metrics.total_turns} giliran memiliki skor valid."
            ]
            if metrics.strongest_dimension:
                key_points.append(
                    f"Strongest dimension: {metrics.strongest_dimension}."
                    if en
                    else f"Dimensi terkuat: {metrics.strongest_dimension}."
                )
            if agg["verified_highlights"]:
                key_points.append(
                    f'Evidence highlight: "{agg["verified_highlights"][0]}".'
                    if en
                    else f'Sorotan bukti: "{agg["verified_highlights"][0]}".'
                )
            top_gaps = (
                [m.title for m in mistakes[:3]]
                if mistakes
                else (
                    [
                        f"Strengthen the {metrics.weakest_dimension} dimension."
                        if en
                        else f"Perkuat dimensi {metrics.weakest_dimension}."
                    ]
                    if metrics.weakest_dimension
                    else []
                )
            )
            next_focus = (
                (
                    f"Focus next practice on the {metrics.weakest_dimension} dimension."
                    if en
                    else f"Fokuskan latihan berikutnya pada dimensi {metrics.weakest_dimension}."
                )
                if metrics.weakest_dimension
                else (
                    "Include all four STAR elements explicitly in every answer."
                    if en
                    else "Lengkapi setiap jawaban dengan keempat unsur STAR secara eksplisit."
                )
            )

        return SummaryResponse(
            request_id=request.request_id,
            session_id=request.session_id,
            style=request.style,
            executive_summary=executive_summary,
            key_points=key_points,
            verified_highlights=agg["verified_highlights"],
            top_gaps=top_gaps,
            next_focus=next_focus,
            metrics=metrics,
            source=source,
            validation_warnings=validation_warnings,
            data_provenance=RealtimeDataProvenance(
                evaluated_at=datetime.now(timezone.utc),
                is_final=True,
                records_processed=agg["total_turns"],
                verified_quotes_count=agg["verified_count"],
                unverified_quotes_discarded=agg["unverified_count"],
                grounded_only=True,
            ),
            metadata=self._metadata(
                agg["rubric"].rubric_version, self._settings.coaching_prompt_version
            ),
        )

    async def instruct(self, request: InstructorRequest) -> InstructorResponse:
        """Diagnose concrete mistakes and provide honest, validated instructor coaching."""
        en = is_english(request.language)
        extraction, scoring, rubric, mistakes = await self._evaluate_single_transcript(
            request_id=request.request_id,
            question_id=request.question_id,
            question=request.question,
            transcript=request.transcript,
            language=request.language,
        )
        verified_count, unverified_count = count_quote_verification(extraction)
        verified_quotes = [
            item.quote
            for dim_name in ("situation", "task", "action", "result")
            for item in getattr(extraction.dimensions, dim_name).evidence
            if item.verified
        ]
        template = build_answer_structure_template(extraction, language=request.language)

        severity_counts = {"high": 0, "medium": 0, "low": 0}
        for m in mistakes:
            severity_counts[m.severity] = severity_counts.get(m.severity, 0) + 1

        grounded_payload = {
            "overall_status": scoring.overall_status.value,
            "overall_score": scoring.overall_percentage,
            "user_question": request.user_question,
            "mistakes": [
                {"code": m.code, "dimension": m.dimension, "severity": m.severity, "title": m.title}
                for m in mistakes
            ],
            "answer_structure_template": template,
        }
        prompt = build_coaching_prompt(
            mode="instructor",
            language=request.language,
            target_role=request.target_role,
            style="detailed",
            user_question=request.user_question or "",
            grounded_data_json=json.dumps(grounded_payload, ensure_ascii=False),
            prompt_version=self._settings.coaching_prompt_version,
        )

        source: CoachingSource = "deterministic_fallback"
        validation_warnings: list[str] = []
        narrative = None
        try:
            raw = await self._llm_client.generate_json(
                prompt=prompt, system_prompt=_COACHING_SYSTEM_PROMPT
            )
            candidate = parse_json_model(raw, _RawInstructorNarrative)
            violations = validate_coaching_output(
                texts=[
                    candidate.instructor_guidance,
                    *candidate.step_by_step_fix,
                    candidate.practice_drill,
                ],
                overall_score=scoring.overall_percentage,
                verified_quotes=verified_quotes,
            )
            if violations:
                logger.warning(
                    "Instructor LLM output rejected by grounding guard request_id=%s count=%d",
                    request.request_id,
                    len(violations),
                )
                validation_warnings.extend(violations)
            else:
                narrative = candidate
                source = "llm_validated"
        except LLMError as exc:
            logger.warning(
                "Instructor LLM error (%s), using deterministic fallback request_id=%s",
                type(exc).__name__,
                request.request_id,
            )
            validation_warnings.append(f"LLM fallback triggered: {type(exc).__name__}")

        if narrative is not None:
            guidance = narrative.instructor_guidance
            step_by_step_fix = narrative.step_by_step_fix
            practice_drill = narrative.practice_drill
        else:
            if mistakes:
                guidance = (
                    (
                        f"Detected {len(mistakes)} improvement note(s) in your answer "
                        f"({severity_counts['high']} high priority). "
                        "Start from high-priority items without adding unexperienced facts."
                    )
                    if en
                    else (
                        f"Ditemukan {len(mistakes)} catatan perbaikan pada jawaban Anda "
                        f"({severity_counts['high']} prioritas tinggi). "
                        "Perbaiki mulai dari kesalahan prioritas tinggi tanpa menambahkan fakta yang tidak dialami."
                    )
                )
                step_by_step_fix = [m.correction_instruction for m in mistakes[:4]]
                practice_drill = (
                    (
                        f"Retry your answer in 60–90 seconds focusing on fixing '{mistakes[0].title}' "
                        "using the S-T-A-R template above."
                    )
                    if en
                    else (
                        f"Ulangi jawaban selama 60–90 detik dengan fokus memperbaiki '{mistakes[0].title}' "
                        "menggunakan kerangka S-T-A-R di atas."
                    )
                )
            else:
                guidance = (
                    "No major structural mistakes were detected; your answer is clear and grounded in verified evidence."
                    if en
                    else (
                        "Tidak ada kesalahan struktural besar yang terdeteksi; jawaban sudah cukup kuat "
                        "dan memuat bukti terverifikasi."
                    )
                )
                step_by_step_fix = (
                    [
                        "Maintain a clear Situation -> Task -> Action -> Result flow.",
                        "Add real outcome metrics if available to sharpen your Result.",
                    ]
                    if en
                    else [
                        "Pertahankan urutan Situation -> Task -> Action -> Result yang jelas.",
                        "Jika ada angka dampak asli, sebutkan untuk memperkuat bagian Result.",
                    ]
                )
                practice_drill = (
                    "Practice answering a similar question within 60 seconds while keeping it concise."
                    if en
                    else "Latih menjawab pertanyaan serupa dalam 60 detik agar alur tetap padat dan fokus."
                )

        return InstructorResponse(
            request_id=request.request_id,
            turn_id=request.turn_id,
            overall_status=scoring.overall_status.value,
            overall_score=scoring.overall_percentage,
            mistakes=mistakes,
            mistake_count_by_severity=severity_counts,
            instructor_guidance=guidance,
            step_by_step_fix=step_by_step_fix,
            practice_drill=practice_drill,
            answer_structure_template=template,
            source=source,
            validation_warnings=validation_warnings,
            data_provenance=RealtimeDataProvenance(
                evaluated_at=datetime.now(timezone.utc),
                is_final=True,
                records_processed=1,
                verified_quotes_count=verified_count,
                unverified_quotes_discarded=unverified_count,
                grounded_only=True,
            ),
            metadata=self._metadata(
                rubric.rubric_version, self._settings.coaching_prompt_version
            ),
        )
