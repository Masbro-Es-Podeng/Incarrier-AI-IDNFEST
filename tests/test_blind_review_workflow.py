"""Unit tests for blind human review export and agreement calculation."""

import csv
from pathlib import Path

import pytest

from scripts.export_blind_review import export_blind_review
from scripts.score_human_review import evaluate_human_review


def test_export_blind_review_creates_12_samples_without_leaking_answers(
    tmp_path: Path,
) -> None:
    """Exported CSV and guide must contain 12 stratified samples and zero expected scores."""
    csv_path = tmp_path / "blind_review_sheet.csv"
    guide_path = tmp_path / "blind_review_guide.md"

    count = export_blind_review(
        output_csv=csv_path,
        output_guide=guide_path,
        stratified_only=True,
    )
    assert count == 12
    assert csv_path.is_file()
    assert guide_path.is_file()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 12
    for row in rows:
        assert row["situation_score"] == ""
        assert row["situation_status"] == ""
        assert row["transcript"] != ""


def test_score_human_review_computes_agreement_and_rejects_invalid_values(
    tmp_path: Path,
) -> None:
    """Completed CSV rows produce valid agreement metrics; invalid values raise ValueError."""
    csv_path = tmp_path / "filled.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "reviewer_name",
                "situation_status",
                "task_status",
                "action_status",
                "result_status",
                "situation_score",
                "task_score",
                "action_score",
                "result_score",
                "relevance_score",
                "communication_clarity_score",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "sample-01",
                "reviewer_name": "Rekan BE",
                "situation_status": "SUPPORTED",
                "task_status": "SUPPORTED",
                "action_status": "SUPPORTED",
                "result_status": "SUPPORTED",
                "situation_score": "4",
                "task_score": "4",
                "action_score": "4",
                "result_score": "4",
                "relevance_score": "4",
                "communication_clarity_score": "4",
            }
        )
        writer.writerow(
            {
                "sample_id": "sample-08",
                "reviewer_name": "Rekan BE",
                "situation_status": "INSUFFICIENT_EVIDENCE",
                "task_status": "INSUFFICIENT_EVIDENCE",
                "action_status": "INSUFFICIENT_EVIDENCE",
                "result_status": "INSUFFICIENT_EVIDENCE",
                "situation_score": "0",
                "task_score": "0",
                "action_score": "0",
                "result_score": "0",
                "relevance_score": "0",
                "communication_clarity_score": "0",
            }
        )

    report = evaluate_human_review(csv_path=csv_path)
    assert report["reviewed_samples"] == 2
    assert report["reviewers"] == ["Rekan BE"]
    assert report["status_agreement"] == 1.0
    assert report["icc_2_1_all_dimensions"] == 1.0
    assert report["mae_0_to_4"] == 0.0

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        csv_path.read_text(encoding="utf-8-sig").replace(",4,", ",9,", 1),
        encoding="utf-8-sig",
    )
    with pytest.raises(ValueError):
        evaluate_human_review(csv_path=bad_csv)
