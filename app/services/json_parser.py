"""Shared JSON parsing helper for LLM outputs wrapped in optional code fences."""

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMMalformedOutputError

ModelT = TypeVar("ModelT", bound=BaseModel)

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


def parse_json_model(raw_text: str, model_cls: type[ModelT]) -> ModelT:
    """Strip optional markdown code fences, parse JSON, and validate against model_cls."""
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMMalformedOutputError("LLM output is not valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise LLMMalformedOutputError("LLM output JSON root must be an object.")

    try:
        return model_cls.model_validate(parsed)
    except ValidationError as exc:
        raise LLMMalformedOutputError(
            f"LLM output JSON does not match expected {model_cls.__name__} schema."
        ) from exc
