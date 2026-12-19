"""Deterministic STAR scorer separated from LLM extraction (PRD v3.0 Section 9.1-9.3)."""

import re

from app.schemas.evidence import (
    DimensionResult,
    DimensionStatus,
    EvidenceExtractResponse,
    EvidenceItem,
)
from app.schemas.question_bank import QuestionItem
from app.schemas.rubric import RubricDimensionName, STARRubric
from app.schemas.scoring import (
    DimensionScore,
    OverallEvaluationStatus,
    ScoringResult,
)
from app.services.probe_selector import select_curated_probe
from app.services.status_classifier import (
    has_numeric_detail,
    has_self_pronoun,
    is_team_only_contribution,
)

_WORD_RE = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)
_MULTI_STEP_RE = re.compile(
    r"\b(?:lalu|kemudian|selanjutnya|setelah itu|serta|dan)\b|,",
    flags=re.IGNORECASE,
)
_OUTCOME_UNIT_RE = re.compile(
    r"\b(?:persen|menit|jam|hari|minggu|bulan|nilai|tingkat|berkurang|meningkat|hilang|turun|naik)\b|%",
    flags=re.IGNORECASE,
)
_ROLE_CUE_RE = re.compile(
    r"\b(?:tugas|tanggung jawab|peran|target|diminta|ditugaskan|koordinator|ketua|kebagian)\b",
    flags=re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "yang",
        "dan",
        "di",
        "ke",
        "dari",
        "pada",
        "untuk",
        "dengan",
        "saat",
        "ketika",
        "atau",
        "anda",
        "saya",
        "ini",
        "itu",
        "ceritakan",
        "pengalaman",
        "bagaimana",
        "apa",
        "cara",
        "dalam",
        "tidak",
        "ya",
        "adalah",
        "sebagai",
        "bisa",
        "dapat",
    }
)


def _extract_tokens(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens excluding common stopwords."""
    return {
        token.casefold()
        for token in _WORD_RE.findall(text)
        if len(token) > 2 and token.casefold() not in _STOPWORDS
    }


def _score_star_dimension(
    dim_name: RubricDimensionName,
    dim_result: DimensionResult,
) -> tuple[int, str]:
    """Score one S/T/A/R dimension (0-4) using only verified evidence."""
    verified_items: list[EvidenceItem] = [
        item for item in dim_result.evidence if item.verified
    ]

    if dim_result.status in {
        DimensionStatus.INSUFFICIENT_EVIDENCE,
        DimensionStatus.INVALID,
    } or not verified_items:
        return (
            0,
            "Tidak ada kutipan terverifikasi untuk dimensi ini sehingga skor ditetapkan 0.",
        )

    joined_quotes = " ".join(item.quote for item in verified_items)
    quote_words = len(joined_quotes.split())

    if dim_result.status == DimensionStatus.PARTIAL:
        if is_team_only_contribution(verified_items):
            return (
                2,
                "Bukti terverifikasi ditemukan, tetapi masih memakai kata ganti tim tanpa peran/aksi personal yang jelas.",
            )
        if quote_words >= 6 and (
            has_numeric_detail(joined_quotes) or has_self_pronoun(joined_quotes)
        ):
            return (
                2,
                "Terdapat bukti awal terverifikasi, namun detail spesifik masih perlu dilengkapi.",
            )
        return (
            1,
            "Bukti yang ditemukan sangat umum/singkat dan belum menunjukkan rincian konkret.",
        )

    # DimensionStatus.SUPPORTED
    if quote_words < 5 and not has_numeric_detail(joined_quotes):
        return (
            2,
            "Kutipan terverifikasi terlalu ringkas untuk dinilai sebagai bukti lengkap.",
        )

    is_rich = False
    if dim_name == RubricDimensionName.SITUATION:
        is_rich = (
            quote_words >= 12
            or has_numeric_detail(joined_quotes)
            or len(verified_items) >= 2
        )
    elif dim_name == RubricDimensionName.TASK:
        is_rich = (
            quote_words >= 10 and bool(_ROLE_CUE_RE.search(joined_quotes))
        ) or len(verified_items) >= 2
    elif dim_name == RubricDimensionName.ACTION:
        is_rich = (
            quote_words >= 14
            and has_self_pronoun(joined_quotes)
            and bool(_MULTI_STEP_RE.search(joined_quotes))
        ) or len(verified_items) >= 2
    elif dim_name == RubricDimensionName.RESULT:
        is_rich = (
            has_numeric_detail(joined_quotes)
            or (quote_words >= 10 and bool(_OUTCOME_UNIT_RE.search(joined_quotes)))
            or len(verified_items) >= 2
        )

    if is_rich:
        return (
            4,
            "Bukti terverifikasi spesifik, konkret, dan memenuhi kriteria tingkat tertinggi rubrik.",
        )
    return (
        3,
        "Bukti terverifikasi jelas dan memenuhi kriteria dasar dimensi.",
    )


def _score_relevance(
    question_text: str,
    transcript: str,
    verified_star_count: int,
    question_item: QuestionItem | None,
) -> tuple[int, str]:
    """Score relevance (0-4) against curated keywords or question content tokens."""
    transcript_tokens = _extract_tokens(transcript)
    if question_item is not None and question_item.expected_keywords:
        target_keywords = {kw.casefold() for kw in question_item.expected_keywords}
    else:
        target_keywords = _extract_tokens(question_text)

    overlap = len(transcript_tokens & target_keywords)

    if verified_star_count == 0 and overlap == 0:
        return (
            0,
            "Jawaban tidak memuat bukti STAR terverifikasi maupun keterkaitan dengan topik pertanyaan.",
        )
    if verified_star_count == 0 and overlap <= 1:
        return (
            0,
            "Jawaban hanya berisi pernyataan umum tanpa bukti pengalaman yang menjawab pertanyaan.",
        )
    if overlap >= 2 and verified_star_count >= 3:
        return (
            4,
            "Jawaban sangat relevan dengan kompetensi pertanyaan dan didukung bukti STAR kuat.",
        )
    if overlap >= 1 and verified_star_count >= 2:
        return (
            3,
            "Jawaban relevan dengan pertanyaan dan memiliki pengalaman pendukung yang cukup.",
        )
    if overlap >= 1 or verified_star_count >= 1:
        return (
            2 if len(transcript.split()) >= 10 else 1,
            "Keterkaitan jawaban dengan inti pertanyaan baru terlihat sebagian.",
        )
    return (1, "Keterkaitan jawaban dengan inti pertanyaan masih sangat minim.")


def _score_communication_clarity(
    transcript: str,
    min_words: int,
    supported_count: int,
    verified_star_count: int,
) -> tuple[int, str]:
    """Score structural communication clarity (0-4), independent of accent or register."""
    word_count = len(transcript.split())
    if word_count < min_words or verified_star_count == 0:
        return (
            0,
            "Transkrip terlalu pendek atau belum memiliki struktur pengalaman yang dapat diikuti.",
        )
    if verified_star_count == 1:
        return (
            1,
            "Alur jawaban baru memuat satu unsur pengalaman sehingga struktur cerita belum terbentuk.",
        )
    if verified_star_count == 2:
        return (
            2,
            "Alur cerita cukup terbaca tetapi masih ada bagian STAR yang terlewat.",
        )
    if verified_star_count == 3:
        return (
            3,
            "Penyampaian cukup runtut dan jelas dengan sebagian besar unsur STAR terpenuhi.",
        )
    if supported_count >= 3:
        return (
            4,
            "Alur jawaban sangat jelas, runtut, dan mencakup keempat unsur STAR.",
        )
    return (
        3,
        "Keempat unsur STAR muncul, namun beberapa bagian masih perlu dipertajam.",
    )


def score_star_evidence(
    extraction: EvidenceExtractResponse,
    question_text: str,
    transcript: str,
    rubric: STARRubric,
    question_item: QuestionItem | None = None,
) -> ScoringResult:
    """Compute reproducible deterministic scores from validated STAR evidence."""
    star_names = (
        RubricDimensionName.SITUATION,
        RubricDimensionName.TASK,
        RubricDimensionName.ACTION,
        RubricDimensionName.RESULT,
    )

    dimension_scores: dict[RubricDimensionName, DimensionScore] = {}
    verified_star_count = 0
    supported_star_count = 0

    for dim_name in star_names:
        dim_result: DimensionResult = getattr(extraction.dimensions, dim_name.value)
        verified_quotes = [
            item.quote for item in dim_result.evidence if item.verified
        ]
        if verified_quotes:
            verified_star_count += 1
        if dim_result.status == DimensionStatus.SUPPORTED and verified_quotes:
            supported_star_count += 1

        raw_score, rationale = _score_star_dimension(dim_name, dim_result)
        if extraction.status == "failed":
            raw_score = 0
            rationale = "Ekstraksi gagal validasi kutipan sehingga skor ditetapkan 0."

        spec = rubric.get_dimension(dim_name)
        level_label = next(
            lvl.label for lvl in spec.levels if lvl.score == raw_score
        )
        dimension_scores[dim_name] = DimensionScore(
            dimension=dim_name,
            score=raw_score,
            weight=spec.weight,
            weighted_points=round(raw_score * spec.weight, 4),
            level_label=level_label,
            evidence_status=dim_result.status,
            verified_quotes=verified_quotes,
            rationale=rationale,
        )

    rel_score, rel_rationale = _score_relevance(
        question_text=question_text,
        transcript=transcript,
        verified_star_count=verified_star_count,
        question_item=question_item,
    )
    if extraction.status == "failed":
        rel_score = 0
        rel_rationale = "Relevansi tidak dapat dinilai karena kutipan gagal validasi."

    rel_spec = rubric.get_dimension(RubricDimensionName.RELEVANCE)
    dimension_scores[RubricDimensionName.RELEVANCE] = DimensionScore(
        dimension=RubricDimensionName.RELEVANCE,
        score=rel_score,
        weight=rel_spec.weight,
        weighted_points=round(rel_score * rel_spec.weight, 4),
        level_label=next(lvl.label for lvl in rel_spec.levels if lvl.score == rel_score),
        evidence_status=None,
        verified_quotes=[],
        rationale=rel_rationale,
    )

    policy = rubric.insufficient_evidence_policy
    clarity_score, clarity_rationale = _score_communication_clarity(
        transcript=transcript,
        min_words=policy.min_transcript_words,
        supported_count=supported_star_count,
        verified_star_count=verified_star_count,
    )
    if extraction.status == "failed":
        clarity_score = 0
        clarity_rationale = "Kejelasan komunikasi tidak dinilai karena bukti tidak valid."

    clarity_spec = rubric.get_dimension(RubricDimensionName.COMMUNICATION_CLARITY)
    dimension_scores[RubricDimensionName.COMMUNICATION_CLARITY] = DimensionScore(
        dimension=RubricDimensionName.COMMUNICATION_CLARITY,
        score=clarity_score,
        weight=clarity_spec.weight,
        weighted_points=round(clarity_score * clarity_spec.weight, 4),
        level_label=next(
            lvl.label for lvl in clarity_spec.levels if lvl.score == clarity_score
        ),
        evidence_status=None,
        verified_quotes=[],
        rationale=clarity_rationale,
    )

    insufficient_reasons: list[str] = []
    word_count = len(transcript.split())
    if word_count < policy.min_transcript_words:
        insufficient_reasons.append(
            f"Transkrip terlalu pendek ({word_count} kata; minimal {policy.min_transcript_words} kata)."
        )
    if verified_star_count < policy.min_verified_star_dimensions:
        insufficient_reasons.append(
            f"Baru {verified_star_count} dimensi STAR yang memiliki bukti terverifikasi "
            f"(minimal {policy.min_verified_star_dimensions})."
        )
    if policy.require_non_zero_relevance and rel_score == 0:
        insufficient_reasons.append(
            "Jawaban belum menunjukkan keterkaitan bukti yang cukup dengan pertanyaan."
        )

    if extraction.status == "failed":
        overall_status = OverallEvaluationStatus.INVALID
        overall_score = None
        overall_percentage = None
        insufficient_reasons.append(
            "Seluruh kutipan kandidat gagal diverifikasi terhadap transkrip."
        )
    elif insufficient_reasons:
        overall_status = OverallEvaluationStatus.INSUFFICIENT_EVIDENCE
        overall_score = None
        overall_percentage = None
    else:
        overall_status = OverallEvaluationStatus.SCORED
        overall_score = round(
            sum(item.weighted_points for item in dimension_scores.values()), 2
        )
        overall_percentage = round((overall_score / 4.0) * 100.0, 1)

    suggested_probe = select_curated_probe(
        dimensions=extraction.dimensions,
        question_item=question_item,
    )

    return ScoringResult(
        overall_status=overall_status,
        overall_score=overall_score,
        overall_percentage=overall_percentage,
        rubric_version=rubric.rubric_version,
        rubric_status=rubric.status,
        insufficient_reasons=insufficient_reasons,
        dimensions=dimension_scores,
        suggested_probe=suggested_probe,
    )
