"""Versioned loader for STAR rubrics and curated question banks."""

from functools import lru_cache
import json
from pathlib import Path
import re

from app.schemas.question_bank import QuestionBank, QuestionItem
from app.schemas.rubric import STARRubric

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _resolve_versioned_json(version: str, data_dir: Path) -> Path:
    """Resolve and verify a versioned JSON artifact path inside data_dir."""
    if not _SAFE_VERSION_RE.match(version):
        raise ValueError(f"Invalid version identifier: {version!r}")

    path = data_dir / f"{version}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Content artifact not found: {path.name}")
    return path


@lru_cache(maxsize=8)
def load_rubric(
    rubric_version: str = "rubric_star_v1",
    data_dir: Path = DATA_DIR,
) -> STARRubric:
    """Load and validate a versioned STAR rubric JSON file."""
    path = _resolve_versioned_json(rubric_version, data_dir)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return STARRubric.model_validate(raw)


@lru_cache(maxsize=8)
def load_question_bank(
    bank_version: str = "question_bank_v1",
    data_dir: Path = DATA_DIR,
) -> QuestionBank:
    """Load and validate a versioned curated question bank JSON file."""
    path = _resolve_versioned_json(bank_version, data_dir)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return QuestionBank.model_validate(raw)


def find_question(
    question_id: str | None,
    bank_version: str = "question_bank_v1",
    data_dir: Path = DATA_DIR,
) -> QuestionItem | None:
    """Return QuestionItem matching question_id, or None if absent/unregistered."""
    if not question_id:
        return None
    bank = load_question_bank(bank_version=bank_version, data_dir=data_dir)
    return bank.get_by_id(question_id)
