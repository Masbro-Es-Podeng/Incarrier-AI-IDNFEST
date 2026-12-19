"""Compute inter-rater agreement between a filled blind review CSV and baseline annotations."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from app.schemas.rubric import RubricDimensionName
from scripts.benchmark_pipeline import STAR_DIMS, _compute_icc_2_1

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
VALID_STATUSES = frozenset({"SUPPORTED", "PARTIAL", "INSUFFICIENT_EVIDENCE"})


def _parse_score(raw: str, sample_id: str, column: str) -> int:
    """Validate and parse an integer rubric score between 0 and 4."""
    cleaned = raw.strip()
    if cleaned not in {"0", "1", "2", "3", "4"}:
        raise ValueError(
            f"Invalid score {raw!r} for sample '{sample_id}' column '{column}' (must be 0..4)."
        )
    return int(cleaned)


def _parse_status(raw: str, sample_id: str, column: str) -> str:
    """Validate and normalize STAR dimension status string."""
    cleaned = raw.strip().upper()
    if cleaned not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status {raw!r} for sample '{sample_id}' column '{column}' "
            f"(must be one of {sorted(VALID_STATUSES)})."
        )
    return cleaned


def evaluate_human_review(
    csv_path: Path,
    annotations_path: Path = DATASET_DIR / "benchmark_annotations.json",
) -> dict[str, Any]:
    """Compare completed blind review rows against baseline annotations."""
    ann_payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    annotations_by_id = {
        item["sample_id"]: item for item in ann_payload["annotations"]
    }

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if any(
                (row.get(f"{dim}_score") or "").strip() for dim in STAR_DIMS
            ):
                rows.append(row)

    if not rows:
        raise ValueError(
            "No scored rows found in blind review CSV. Fill in the score and status columns first."
        )

    reviewers: set[str] = set()
    status_matches = 0
    status_checks = 0
    base_scores: list[float] = []
    rev_scores: list[float] = []
    per_dim_base: dict[str, list[float]] = {d.value: [] for d in RubricDimensionName}
    per_dim_rev: dict[str, list[float]] = {d.value: [] for d in RubricDimensionName}
    disagreements: list[dict[str, Any]] = []

    for row in rows:
        sample_id = (row.get("sample_id") or "").strip()
        if sample_id not in annotations_by_id:
            raise ValueError(f"Unknown sample_id in CSV: {sample_id!r}")

        reviewer = (row.get("reviewer_name") or "").strip() or "unspecified_reviewer"
        reviewers.add(reviewer)
        ann = annotations_by_id[sample_id]

        sample_status_diffs: list[dict[str, str]] = []
        sample_score_diffs: list[dict[str, int | str]] = []

        for dim_name in STAR_DIMS:
            rev_status = _parse_status(
                row.get(f"{dim_name}_status") or "",
                sample_id=sample_id,
                column=f"{dim_name}_status",
            )
            base_status = ann["expected_dimensions"][dim_name]["expected_status"]
            status_checks += 1
            if rev_status == base_status:
                status_matches += 1
            else:
                sample_status_diffs.append(
                    {
                        "dimension": dim_name,
                        "baseline": base_status,
                        "reviewer": rev_status,
                    }
                )

        for rub_dim in RubricDimensionName:
            col = f"{rub_dim.value}_score"
            rev_val = _parse_score(
                row.get(col) or "", sample_id=sample_id, column=col
            )
            base_val = int(ann["reference_scores"][rub_dim.value])

            base_scores.append(float(base_val))
            rev_scores.append(float(rev_val))
            per_dim_base[rub_dim.value].append(float(base_val))
            per_dim_rev[rub_dim.value].append(float(rev_val))

            if abs(rev_val - base_val) > 1:
                sample_score_diffs.append(
                    {
                        "dimension": rub_dim.value,
                        "baseline_score": base_val,
                        "reviewer_score": rev_val,
                    }
                )

        if sample_status_diffs or sample_score_diffs:
            disagreements.append(
                {
                    "sample_id": sample_id,
                    "status_diffs": sample_status_diffs,
                    "score_diffs_gt_1": sample_score_diffs,
                }
            )

    abs_diffs = [abs(b - r) for b, r in zip(base_scores, rev_scores)]
    return {
        "reviewed_samples": len(rows),
        "reviewers": sorted(reviewers),
        "second_reviewer_checked": len(rows) > 0,
        "status_agreement": round(
            status_matches / status_checks if status_checks else 0.0, 4
        ),
        "icc_2_1_all_dimensions": _compute_icc_2_1(base_scores, rev_scores),
        "mae_0_to_4": round(sum(abs_diffs) / len(abs_diffs), 4) if abs_diffs else 0.0,
        "within_1_point_rate": round(
            sum(1 for d in abs_diffs if d <= 1.0) / len(abs_diffs), 4
        )
        if abs_diffs
        else 0.0,
        "per_dimension_icc": {
            dim_key: _compute_icc_2_1(per_dim_base[dim_key], per_dim_rev[dim_key])
            for dim_key in per_dim_base
        },
        "disagreements_to_adjudicate": disagreements,
    }


def main() -> None:
    """CLI entrypoint to compute agreement from a completed blind review CSV."""
    parser = argparse.ArgumentParser(
        description="Compute inter-rater agreement from completed blind review CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to completed blind_review_sheet.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save JSON agreement report.",
    )
    args = parser.parse_args()

    report = evaluate_human_review(csv_path=args.csv)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
