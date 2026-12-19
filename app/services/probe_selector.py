"""Deterministic probe selector using curated question bank prompts."""

from app.schemas.evidence import DimensionResult, DimensionStatus, STARDimensions
from app.schemas.question_bank import ProbeDimension, QuestionItem
from app.schemas.scoring import ProbeSuggestion

_DEFAULT_PROBE_PRIORITY: tuple[ProbeDimension, ...] = (
    ProbeDimension.ACTION,
    ProbeDimension.RESULT,
    ProbeDimension.TASK,
    ProbeDimension.SITUATION,
)

_ANCHOR_FIRST_PRIORITY: tuple[ProbeDimension, ...] = (
    ProbeDimension.SITUATION,
    ProbeDimension.TASK,
    ProbeDimension.ACTION,
    ProbeDimension.RESULT,
)

_FALLBACK_PROMPTS: dict[ProbeDimension, str] = {
    ProbeDimension.SITUATION: (
        "Boleh ceritakan konteks kegiatannya—misalnya saat proyek kuliah, organisasi, "
        "PKL, atau kerja—dan masalah apa yang sedang dihadapi saat itu?"
    ),
    ProbeDimension.TASK: (
        "Pada situasi tersebut, apa peran atau tanggung jawab spesifik yang menjadi bagian Anda sendiri?"
    ),
    ProbeDimension.ACTION: (
        "Langkah konkret apa yang Anda lakukan sendiri untuk menangani situasi atau tugas tersebut?"
    ),
    ProbeDimension.RESULT: (
        "Setelah tindakan tersebut dilakukan, apa hasil, perubahan, atau pelajaran yang didapat?"
    ),
}


def _dimension_needs_probe(dim: DimensionResult) -> bool:
    """Return True if a STAR dimension lacks sufficient verified evidence."""
    return dim.status in {
        DimensionStatus.INSUFFICIENT_EVIDENCE,
        DimensionStatus.PARTIAL,
        DimensionStatus.INVALID,
    }


def select_curated_probe(
    dimensions: STARDimensions,
    question_item: QuestionItem | None = None,
) -> ProbeSuggestion | None:
    """Select one curated follow-up probe when STAR evidence is incomplete.

    Never invents free-form LLM probes; always draws from the human-reviewed
    question bank or curated fallback templates.
    """
    verified_dim_count = sum(
        1
        for dim_name in ("situation", "task", "action", "result")
        if any(item.verified for item in getattr(dimensions, dim_name).evidence)
    )
    priority = (
        _ANCHOR_FIRST_PRIORITY if verified_dim_count == 0 else _DEFAULT_PROBE_PRIORITY
    )

    for probe_dim in priority:
        dim_result: DimensionResult = getattr(dimensions, probe_dim.value)
        if not _dimension_needs_probe(dim_result):
            continue

        reason = (
            dim_result.missing_information[0]
            if dim_result.missing_information
            else f"Bukti untuk dimensi {probe_dim.value} berstatus {dim_result.status.value}."
        )

        if question_item is not None and probe_dim in question_item.probes:
            curated = question_item.probes[probe_dim]
            return ProbeSuggestion(
                probe_id=curated.probe_id,
                dimension=probe_dim,
                prompt=curated.prompt,
                reason=reason,
                source="curated_question_bank",
            )

        return ProbeSuggestion(
            probe_id=f"fallback-{probe_dim.value}-v1",
            dimension=probe_dim,
            prompt=_FALLBACK_PROMPTS[probe_dim],
            reason=reason,
            source="curated_fallback",
        )

    return None
