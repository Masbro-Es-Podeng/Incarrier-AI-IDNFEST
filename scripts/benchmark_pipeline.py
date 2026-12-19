"""End-to-end benchmark runner for STAR extraction, scoring agreement, and latency (Gate G3)."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import time
from typing import Any

from app.core.config import Settings, get_settings
from app.llm.base import LLMClient, LLMRateLimitError
from app.llm.provider_client import create_llm_client
from app.schemas.evidence import DimensionStatus
from app.schemas.interview import InterviewEvaluateOptions, InterviewEvaluateRequest
from app.schemas.rubric import RubricDimensionName
from app.services.interview_evaluator import InterviewEvaluatorService

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
STAR_DIMS = ("situation", "task", "action", "result")


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = pos - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _compute_icc_2_1(ref_vals: list[float], sys_vals: list[float]) -> float | None:
    """Compute two-way random single-measure absolute-agreement ICC(2,1) in pure Python."""
    n = len(ref_vals)
    if n < 2:
        return None
    k = 2.0
    means = [(r + s) / 2.0 for r, s in zip(ref_vals, sys_vals)]
    grand_mean = sum(means) / n

    ss_total = sum((x - grand_mean) ** 2 for x in ref_vals) + sum(
        (x - grand_mean) ** 2 for x in sys_vals
    )
    ss_rows = k * sum((m - grand_mean) ** 2 for m in means)

    col_mean_ref = sum(ref_vals) / n
    col_mean_sys = sum(sys_vals) / n
    ss_cols = n * ((col_mean_ref - grand_mean) ** 2 + (col_mean_sys - grand_mean) ** 2)
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    if denom <= 0:
        return 1.0 if ss_err == 0 and ss_cols == 0 else 0.0
    return round((ms_rows - ms_err) / denom, 4)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Return rounded precision, recall, and F1."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


async def run_benchmark(
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    dataset_dir: Path = DATASET_DIR,
    delay_seconds: float = 0.0,
    include_feedback: bool = True,
) -> dict[str, Any]:
    """Run full InterviewEvaluatorService benchmark over benchmark_answers.json."""
    active_settings = settings or get_settings()
    active_client = llm_client or create_llm_client(active_settings)
    evaluator = InterviewEvaluatorService(
        llm_client=active_client, settings=active_settings
    )

    samples_payload = json.loads(
        (dataset_dir / "benchmark_answers.json").read_text(encoding="utf-8")
    )
    ann_payload = json.loads(
        (dataset_dir / "benchmark_annotations.json").read_text(encoding="utf-8")
    )
    samples = samples_payload["samples"]
    annotations_by_id = {
        item["sample_id"]: item for item in ann_payload["annotations"]
    }

    total_quotes_proposed = 0
    total_quotes_verified = 0
    status_matches = 0
    status_checks = 0
    overall_status_matches = 0

    dim_counts: dict[str, dict[str, int]] = {
        dim: {"tp": 0, "fp": 0, "fn": 0} for dim in STAR_DIMS
    }
    ref_all_scores: list[float] = []
    sys_all_scores: list[float] = []
    per_dim_ref: dict[str, list[float]] = {d.value: [] for d in RubricDimensionName}
    per_dim_sys: dict[str, list[float]] = {d.value: [] for d in RubricDimensionName}

    latencies_ms: list[float] = []
    llm_validated_feedback = 0
    fallback_feedback = 0
    failure_cases: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        if idx > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

        req = InterviewEvaluateRequest(
            request_id=sample["id"],
            turn_id=f"bench-turn-{idx + 1}",
            question_id=sample["question_id"],
            question=sample["question"],
            language=sample["language"],
            source_modality=sample.get("source_modality", "text"),
            transcript=sample["transcript"],
            options=InterviewEvaluateOptions(
                include_summary=True,
                include_feedback=include_feedback,
            ),
        )
        t0 = time.perf_counter()
        resp = None
        for attempt in range(4):
            try:
                resp = await evaluator.evaluate(req)
                break
            except LLMRateLimitError:
                if attempt == 3:
                    raise
                await asyncio.sleep(15.0 * (attempt + 1))
        assert resp is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ann = annotations_by_id[sample["id"]]
        if resp.scoring.overall_status.value == ann["expected_overall_status"]:
            overall_status_matches += 1

        if resp.feedback is not None:
            if resp.feedback.source == "llm_validated":
                llm_validated_feedback += 1
            else:
                fallback_feedback += 1

        sample_mismatches: list[dict[str, str]] = []
        for dim_name in STAR_DIMS:
            actual_dim = getattr(resp.evidence.dimensions, dim_name)
            expected_status = ann["expected_dimensions"][dim_name]["expected_status"]

            total_quotes_proposed += len(actual_dim.evidence)
            total_quotes_verified += sum(
                1 for item in actual_dim.evidence if item.verified
            )

            status_checks += 1
            if actual_dim.status.value == expected_status:
                status_matches += 1
            else:
                sample_mismatches.append(
                    {
                        "dimension": dim_name,
                        "expected": expected_status,
                        "actual": actual_dim.status.value,
                    }
                )

            pred_positive = actual_dim.status in {
                DimensionStatus.SUPPORTED,
                DimensionStatus.PARTIAL,
            }
            gold_positive = expected_status in {"SUPPORTED", "PARTIAL"}
            if pred_positive and gold_positive:
                dim_counts[dim_name]["tp"] += 1
            elif pred_positive and not gold_positive:
                dim_counts[dim_name]["fp"] += 1
            elif not pred_positive and gold_positive:
                dim_counts[dim_name]["fn"] += 1

        for rub_dim in RubricDimensionName:
            ref_val = float(ann["reference_scores"][rub_dim.value])
            sys_val = float(resp.scoring.dimensions[rub_dim].score)
            ref_all_scores.append(ref_val)
            sys_all_scores.append(sys_val)
            per_dim_ref[rub_dim.value].append(ref_val)
            per_dim_sys[rub_dim.value].append(sys_val)

        if (
            sample_mismatches
            or not resp.evidence.validation.all_quotes_verified
            or resp.scoring.overall_status.value != ann["expected_overall_status"]
        ):
            failure_cases.append(
                {
                    "sample_id": sample["id"],
                    "category": sample["category"],
                    "expected_overall_status": ann["expected_overall_status"],
                    "actual_overall_status": resp.scoring.overall_status.value,
                    "all_quotes_verified": resp.evidence.validation.all_quotes_verified,
                    "status_mismatches": sample_mismatches,
                }
            )

    total_tp = sum(v["tp"] for v in dim_counts.values())
    total_fp = sum(v["fp"] for v in dim_counts.values())
    total_fn = sum(v["fn"] for v in dim_counts.values())
    abs_diffs = [abs(r - s) for r, s in zip(ref_all_scores, sys_all_scores)]

    per_dimension_scoring = {
        dim_key: {
            "mae": round(
                sum(abs(r - s) for r, s in zip(per_dim_ref[dim_key], per_dim_sys[dim_key]))
                / len(per_dim_ref[dim_key]),
                4,
            ),
            "icc": _compute_icc_2_1(per_dim_ref[dim_key], per_dim_sys[dim_key]),
        }
        for dim_key in per_dim_ref
    }

    return {
        "benchmark_dataset_version": samples_payload["dataset_version"],
        "annotation_status": ann_payload["annotation_status"],
        "second_reviewer_checked": ann_payload["second_reviewer_checked"],
        "metadata": {
            "model": active_client.model_name,
            "prompt_version": active_settings.prompt_version,
            "feedback_prompt_version": active_settings.feedback_prompt_version,
            "rubric_version": active_settings.rubric_version,
            "question_bank_version": active_settings.question_bank_version,
            "extractor_version": active_settings.extractor_version,
        },
        "total_samples": len(samples),
        "extraction_metrics": {
            "total_quotes_proposed": total_quotes_proposed,
            "total_quotes_verified": total_quotes_verified,
            "quote_validity_rate": round(
                total_quotes_verified / total_quotes_proposed
                if total_quotes_proposed > 0
                else 1.0,
                4,
            ),
            "dimension_status_agreement": round(
                status_matches / status_checks if status_checks > 0 else 0.0, 4
            ),
            "micro_evidence_detection": _prf(total_tp, total_fp, total_fn),
            "per_dimension_evidence_detection": {
                dim: _prf(v["tp"], v["fp"], v["fn"]) for dim, v in dim_counts.items()
            },
        },
        "scoring_metrics": {
            "overall_status_accuracy": round(
                overall_status_matches / len(samples) if samples else 0.0, 4
            ),
            "icc_2_1_all_dimensions": _compute_icc_2_1(ref_all_scores, sys_all_scores),
            "mae_0_to_4": round(sum(abs_diffs) / len(abs_diffs), 4)
            if abs_diffs
            else 0.0,
            "within_1_point_rate": round(
                sum(1 for d in abs_diffs if d <= 1.0) / len(abs_diffs), 4
            )
            if abs_diffs
            else 0.0,
            "per_dimension": per_dimension_scoring,
        },
        "feedback_metrics": {
            "enabled": include_feedback,
            "llm_validated_count": llm_validated_feedback,
            "deterministic_fallback_count": fallback_feedback,
        },
        "latency_ms": {
            "p50": _percentile(latencies_ms, 50),
            "p95": _percentile(latencies_ms, 95),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 2)
            if latencies_ms
            else 0.0,
            "max": round(max(latencies_ms), 2) if latencies_ms else 0.0,
        },
        "known_limitations": [
            "Annotation baseline masih berstatus single-draft (second_reviewer_checked=false); perlu adjudikasi oleh minimal 2 evaluator manusia sebelum klaim validasi produksi.",
            "Sampel masih berupa teks kurasi & simulasi STT (belum menggunakan audio rekaman pengguna nyata / uji WER suara).",
        ],
        "failure_cases": failure_cases,
    }


def main() -> None:
    """CLI entrypoint for running end-to-end Gate G3 benchmark."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end STAR evaluation benchmark (Gate G3)."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between samples.",
    )
    parser.add_argument(
        "--skip-feedback",
        action="store_true",
        help="Skip LLM feedback writer step during benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save JSON benchmark report.",
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            delay_seconds=args.delay,
            include_feedback=not args.skip_feedback,
        )
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
