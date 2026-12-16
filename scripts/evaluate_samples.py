"""Smoke evaluation script for STAR Evidence Extractor against sample annotations."""

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.provider_client import create_llm_client
from app.schemas.evidence import EvidenceExtractRequest
from app.services.extractor import STARExtractorService

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


@dataclass(frozen=True)
class EvaluationReport:
    """Summary metrics from running extractor over sample annotations."""

    model: str
    prompt_version: str
    total_samples: int
    total_quotes_proposed: int
    total_quotes_verified: int
    quote_validity_rate: float
    total_dimension_checks: int
    dimension_status_matches: int
    dimension_status_agreement: float
    failure_cases: list[dict[str, Any]]


async def run_evaluation(
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    dataset_dir: Path = DATASET_DIR,
    delay_seconds: float = 0.0,
) -> EvaluationReport:
    """Execute STARExtractorService on sample_answers.json and compare with annotations.json."""
    active_settings = settings or get_settings()
    active_client = llm_client or create_llm_client(active_settings)
    service = STARExtractorService(llm_client=active_client, settings=active_settings)

    samples_data = json.loads(
        (dataset_dir / "sample_answers.json").read_text(encoding="utf-8")
    )["samples"]
    annotations_list = json.loads(
        (dataset_dir / "annotations.json").read_text(encoding="utf-8")
    )["annotations"]
    annotations_by_id = {item["sample_id"]: item for item in annotations_list}

    total_quotes_proposed = 0
    total_quotes_verified = 0
    total_dimension_checks = 0
    dimension_status_matches = 0
    failure_cases: list[dict[str, Any]] = []

    for index, sample in enumerate(samples_data):
        if index > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        req = EvidenceExtractRequest(
            request_id=sample["id"],
            question_id=sample["question_id"],
            question=sample["question"],
            language=sample["language"],
            transcript=sample["transcript"],
        )
        resp = await service.extract(req)
        annotation = annotations_by_id[sample["id"]]
        expected_dims = annotation["expected_dimensions"]

        sample_mismatches: list[dict[str, str]] = []
        for dim_name in ("situation", "task", "action", "result"):
            actual_dim = getattr(resp.dimensions, dim_name)
            expected_status = expected_dims[dim_name]["expected_status"]

            total_quotes_proposed += len(actual_dim.evidence)
            total_quotes_verified += sum(
                1 for item in actual_dim.evidence if item.verified
            )

            total_dimension_checks += 1
            if actual_dim.status.value == expected_status:
                dimension_status_matches += 1
            else:
                sample_mismatches.append(
                    {
                        "dimension": dim_name,
                        "expected": expected_status,
                        "actual": actual_dim.status.value,
                    }
                )

        if sample_mismatches or not resp.validation.all_quotes_verified:
            failure_cases.append(
                {
                    "sample_id": sample["id"],
                    "category": sample["category"],
                    "all_quotes_verified": resp.validation.all_quotes_verified,
                    "status_mismatches": sample_mismatches,
                    "warnings": resp.validation.warnings,
                }
            )

    quote_validity_rate = (
        total_quotes_verified / total_quotes_proposed
        if total_quotes_proposed > 0
        else 1.0
    )
    status_agreement = (
        dimension_status_matches / total_dimension_checks
        if total_dimension_checks > 0
        else 0.0
    )

    return EvaluationReport(
        model=active_client.model_name,
        prompt_version=active_settings.prompt_version,
        total_samples=len(samples_data),
        total_quotes_proposed=total_quotes_proposed,
        total_quotes_verified=total_quotes_verified,
        quote_validity_rate=round(quote_validity_rate, 4),
        total_dimension_checks=total_dimension_checks,
        dimension_status_matches=dimension_status_matches,
        dimension_status_agreement=round(status_agreement, 4),
        failure_cases=failure_cases,
    )


def main() -> None:
    """CLI entrypoint to print JSON evaluation summary."""
    parser = argparse.ArgumentParser(
        description="Run smoke evaluation on STAR dataset samples."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between samples (useful for free-tier rate limits).",
    )
    args = parser.parse_args()

    report = asyncio.run(run_evaluation(delay_seconds=args.delay))
    print(
        json.dumps(
            {
                "model": report.model,
                "prompt_version": report.prompt_version,
                "total_samples": report.total_samples,
                "total_quotes_proposed": report.total_quotes_proposed,
                "total_quotes_verified": report.total_quotes_verified,
                "quote_validity_rate": report.quote_validity_rate,
                "total_dimension_checks": report.total_dimension_checks,
                "dimension_status_matches": report.dimension_status_matches,
                "dimension_status_agreement": report.dimension_status_agreement,
                "failure_cases": report.failure_cases,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
