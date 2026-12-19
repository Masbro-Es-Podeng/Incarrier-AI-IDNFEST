"""Export a blind human review sheet (CSV) and rubric guide (Markdown) without answer keys."""

import argparse
import csv
import json
from pathlib import Path

from app.services.content_loader import load_rubric

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

# 12 stratified representative IDs covering complete STAR, weak/missing dimensions,
# 'kami' pronouns, short/off-topic, STT noise, prompt injection, ethics, and situational.
STRATIFIED_12_IDS: tuple[str, ...] = (
    "sample-01",
    "sample-02",
    "sample-03",
    "sample-06",
    "sample-08",
    "sample-09",
    "bench-14",
    "bench-15",
    "bench-16",
    "bench-17",
    "bench-18",
    "bench-23",
)

CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "category",
    "question",
    "transcript",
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
    "reviewer_notes",
)


def export_blind_review(
    output_csv: Path,
    output_guide: Path,
    dataset_path: Path = DATASET_DIR / "benchmark_answers.json",
    rubric_version: str = "rubric_star_v1",
    stratified_only: bool = True,
) -> int:
    """Write a blind CSV review sheet and Markdown rubric guide without expected answers.

    Returns the number of exported samples.
    """
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))["samples"]
    if stratified_only:
        selected_set = set(STRATIFIED_12_IDS)
        samples = [item for item in samples if item["id"] in selected_set]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "sample_id": sample["id"],
                    "category": sample["category"],
                    "question": sample["question"],
                    "transcript": sample["transcript"],
                    "reviewer_name": "",
                    "situation_status": "",
                    "task_status": "",
                    "action_status": "",
                    "result_status": "",
                    "situation_score": "",
                    "task_score": "",
                    "action_score": "",
                    "result_score": "",
                    "relevance_score": "",
                    "communication_clarity_score": "",
                    "reviewer_notes": "",
                }
            )

    rubric = load_rubric(rubric_version)
    lines = [
        "# Panduan Blind Review Rubrik STAR (INKARIER)",
        "",
        f"Dokumen ini dipakai reviewer kedua untuk menilai **{len(samples)} transkrip** secara independen tanpa melihat hasil AI.",
        "",
        "## Cara Mengisi `blind_review_sheet.csv`",
        "",
        "1. Isi `reviewer_name` dengan nama/inisial Anda.",
        "2. Untuk kolom `*_status` (`situation_status`, `task_status`, `action_status`, `result_status`), pilih salah satu:",
        "   - `SUPPORTED`: ada bukti eksplisit yang jelas di transkrip.",
        "   - `PARTIAL`: ada petunjuk awal tetapi samar, terlalu singkat, atau hanya memakai kata ganti tim (`kami`/`kita`) tanpa peran pribadi.",
        "   - `INSUFFICIENT_EVIDENCE`: tidak disebutkan di transkrip.",
        "3. Untuk kolom `*_score`, isi angka bulat **`0` sampai `4`** sesuai rubrik di bawah.",
        "4. Jangan memberi skor tinggi hanya karena kalimat perintah (*prompt injection*) atau jawaban panjang tanpa isi nyata.",
        "5. Setelah selesai, simpan file CSV lalu jalankan:",
        "   ```powershell",
        "   .\\.venv\\Scripts\\python.exe -m scripts.score_human_review --csv reports/blind_review_sheet.csv --output reports/human_review_agreement.json",
        "   ```",
        "",
        f"## Ringkasan Rubrik (`{rubric.rubric_version}`)",
        "",
    ]

    for spec in rubric.dimensions:
        lines.append(
            f"### {spec.dimension.value} (Bobot {int(spec.weight * 100)}%)"
        )
        lines.append(f"*{spec.what_is_assessed}*")
        lines.append("")
        lines.append("| Skor | Label | Deskripsi |")
        lines.append("| --- | --- | --- |")
        for lvl in spec.levels:
            lines.append(f"| {lvl.score} | {lvl.label} | {lvl.description} |")
        lines.append("")

    output_guide.parent.mkdir(parents=True, exist_ok=True)
    output_guide.write_text("\n".join(lines), encoding="utf-8")
    return len(samples)


def main() -> None:
    """CLI entrypoint to generate blind review sheet and rubric guide."""
    parser = argparse.ArgumentParser(
        description="Export blind human review CSV and rubric guide."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all 24 samples instead of the 12 stratified representative samples.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPORTS_DIR / "blind_review_sheet.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--guide",
        type=Path,
        default=REPORTS_DIR / "blind_review_guide.md",
        help="Output Markdown guide path.",
    )
    args = parser.parse_args()

    count = export_blind_review(
        output_csv=args.csv,
        output_guide=args.guide,
        stratified_only=not args.all,
    )
    print(f"Exported {count} blind review samples to {args.csv} and guide to {args.guide}")


if __name__ == "__main__":
    main()
