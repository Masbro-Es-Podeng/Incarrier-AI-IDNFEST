"""Adaptive Learning Path generator and real-data test grader service."""

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import LLMClient, LLMMalformedOutputError, LLMProviderError
from app.schemas.coaching import (
    CoachingSource,
    FeatureMetadata,
    MistakeItem,
    RealtimeDataProvenance,
)
from app.schemas.evidence import EvidenceExtractRequest
from app.schemas.learning_path import (
    GradedTestItemResult,
    LearningPathGenerateRequest,
    LearningPathGenerateResponse,
    LearningPathGradeRequest,
    LearningPathGradeResponse,
    LearningPathModule,
    LearningPathTestItem,
)
from app.schemas.rubric import RubricDimensionName, STARRubric
from app.schemas.scoring import OverallEvaluationStatus
from app.services.coaching_service import (
    count_quote_verification,
    detect_mistakes,
    is_english,
    normalize_dimension_key,
)
from app.services.content_loader import load_rubric
from app.services.extractor import STARExtractorService
from app.services.json_parser import parse_json_model
from app.services.prompt_builder import build_learning_path_prompt
from app.services.scorer import score_star_evidence

logger = setup_logging()

_LP_SYSTEM_PROMPT = (
    "You are Rina, an interview curriculum designer for INKARIER. "
    "Generate personalized Learning Path modules and valid test items as JSON only."
)
_DEV_SIGNING_SECRET = "inkarier-dev-answer-key-secret"
_MISTAKE_TO_DIMS: dict[str, list[str]] = {
    "TEAM_ONLY_CONTRIBUTION": ["action", "task"],
    "VAGUE_OR_UNMEASURED_RESULT": ["result"],
    "OFF_TOPIC_OR_LOW_RELEVANCE": ["relevance"],
    "WEAK_STRUCTURE_CLARITY": ["communication_clarity"],
    "MISSING_STAR_DIMENSION": ["action", "result", "situation", "task"],
    "TOO_SHORT_OR_INCOMPLETE": ["action", "result", "situation", "task"],
}
_VALID_RUBRIC_DIMS = {
    "situation",
    "task",
    "action",
    "result",
    "relevance",
    "communication_clarity",
}
_DIM_TITLES_ID = {
    "situation": "Membangun Konteks & Masalah (Situation)",
    "task": "Menegaskan Peran & Tanggung Jawab (Task)",
    "action": "Merinci Langkah Pribadi Konkret (Action)",
    "result": "Menyampaikan Dampak & Pembelajaran (Result)",
    "relevance": "Menjaga Relevansi dengan Pertanyaan",
    "communication_clarity": "Menyusun Alur Jawaban yang Jelas",
}
_DIM_TITLES_EN = {
    "situation": "Building Context & Problem (Situation)",
    "task": "Clarifying Personal Role & Ownership (Task)",
    "action": "Detailing Concrete Personal Steps (Action)",
    "result": "Communicating Impact & Learning (Result)",
    "relevance": "Staying Relevant to the Question",
    "communication_clarity": "Structuring a Clear Answer",
}


_VALID_DIFFICULTIES = {"entry", "junior", "intermediate", "senior"}
_DIFFICULTY_ALIASES = {
    "none": "entry",
    "easy": "entry",
    "beginner": "junior",
    "basic": "entry",
    "medium": "intermediate",
    "moderate": "intermediate",
    "hard": "senior",
    "advanced": "senior",
}
_VALID_PRIORITIES = {"high", "medium", "low"}


def _normalize_raw_lp_payload(
    raw_text: str, default_difficulty: str
) -> "_RawLearningPathOutput":
    """Parse LLM JSON and normalize minor casing/alias quirks without fabricating content."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMMalformedOutputError("LLM output is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise LLMMalformedOutputError("LLM output JSON root must be an object.")

    if isinstance(data.get("summary"), str):
        data["summary"] = data["summary"].strip()[:800]

    modules = data.get("modules")
    if isinstance(modules, list):
        for mod in modules:
            if not isinstance(mod, dict):
                continue
            if isinstance(mod.get("target_dimension"), str):
                mod["target_dimension"] = normalize_dimension_key(mod["target_dimension"])
            prio = str(mod.get("priority", "")).strip().lower()
            mod["priority"] = prio if prio in _VALID_PRIORITIES else "medium"
            est = mod.get("estimated_minutes")
            if isinstance(est, (int, float)):
                mod["estimated_minutes"] = max(5, min(180, int(round(est))))
            items = mod.get("test_items")
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    if isinstance(item.get("target_dimension"), str):
                        item["target_dimension"] = normalize_dimension_key(
                            item["target_dimension"]
                        )
                    diff = str(item.get("difficulty", "")).strip().lower()
                    if diff in _VALID_DIFFICULTIES:
                        item["difficulty"] = diff
                    elif diff in _DIFFICULTY_ALIASES:
                        item["difficulty"] = _DIFFICULTY_ALIASES[diff]
                    else:
                        item["difficulty"] = (
                            default_difficulty
                            if default_difficulty in _VALID_DIFFICULTIES
                            else "entry"
                        )
                    opts = item.get("options")
                    if isinstance(opts, list):
                        for opt in opts:
                            if isinstance(opt, dict) and isinstance(opt.get("option_id"), str):
                                opt["option_id"] = opt["option_id"].strip().upper()
                    if isinstance(item.get("correct_option_id"), str):
                        item["correct_option_id"] = item["correct_option_id"].strip().upper()
                    if item.get("test_type") == "star_scenario":
                        item["options"] = []
                        item["correct_option_id"] = None
                    pts = item.get("points")
                    if isinstance(pts, (int, float)):
                        item["points"] = max(1, min(100, int(round(pts))))

    try:
        return _RawLearningPathOutput.model_validate(data)
    except Exception as exc:
        err_summary = getattr(exc, "errors", lambda: [])()
        locs = [f"{'.'.join(str(p) for p in e.get('loc', []))}:{e.get('type')}" for e in err_summary[:5]]
        logger.warning("Learning path schema validation failed fields=%s", locs)
        raise LLMMalformedOutputError(
            "LLM output JSON does not match expected _RawLearningPathOutput schema."
        ) from exc


class InvalidAnswerKeyTokenError(ValueError):
    """Raised when an answer_key_token is invalid, tampered, or missing required keys."""


class _RawLearningPathOutput(BaseModel):
    summary: str = Field(..., min_length=1, max_length=800)
    modules: list[LearningPathModule] = Field(..., min_length=1)


_PRODUCTION_ENVS = {"production", "prod", "staging"}


def _signing_secret(settings: Settings) -> bytes:
    """Return HMAC secret derived from INTERNAL_API_KEY (fail-closed in production)."""
    key = settings.internal_api_key.get_secret_value().strip()
    if not key:
        if settings.app_env.strip().lower() in _PRODUCTION_ENVS:
            raise LLMProviderError(
                "INTERNAL_API_KEY is required in production for answer key signing."
            )
        key = _DEV_SIGNING_SECRET
    return key.encode("utf-8")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def sign_answer_key_token(
    path_id: str, modules: list[LearningPathModule], secret: bytes
) -> str:
    """Create a compact HMAC-SHA256 signed token containing module answer keys."""
    keys: dict[str, dict[str, str]] = {}
    for mod in modules:
        mod_keys = {
            item.item_id: item.correct_option_id
            for item in mod.test_items
            if item.test_type in {"multiple_choice", "error_spotting"}
            and item.correct_option_id is not None
        }
        if mod_keys:
            keys[mod.module_id] = mod_keys
    payload_bytes = json.dumps(
        {"path_id": path_id, "keys": keys}, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_answer_key_token(
    token: str, path_id: str, module_id: str, secret: bytes
) -> dict[str, str]:
    """Verify HMAC signature and extract answer keys for (path_id, module_id)."""
    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise InvalidAnswerKeyTokenError("Invalid answer_key_token format.")

    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        secret, payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise InvalidAnswerKeyTokenError("Invalid answer_key_token encoding.") from exc

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise InvalidAnswerKeyTokenError("Invalid answer_key_token signature.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise InvalidAnswerKeyTokenError("Corrupted answer_key_token payload.") from exc

    if not isinstance(payload, dict) or payload.get("path_id") != path_id:
        raise InvalidAnswerKeyTokenError("answer_key_token does not match path_id.")

    keys = payload.get("keys")
    if not isinstance(keys, dict):
        raise InvalidAnswerKeyTokenError("answer_key_token is missing keys mapping.")

    mod_keys = keys.get(module_id, {})
    if not isinstance(mod_keys, dict):
        raise InvalidAnswerKeyTokenError("Invalid module answer key mapping.")
    return {str(k): str(v) for k, v in mod_keys.items()}


def _redact_modules_answer_keys(
    modules: list[LearningPathModule],
) -> list[LearningPathModule]:
    """Strip correct_option_id from objective items before sending to untrusted clients."""
    redacted: list[LearningPathModule] = []
    for mod in modules:
        items = [
            item.model_copy(update={"correct_option_id": None})
            if item.test_type in {"multiple_choice", "error_spotting"}
            else item
            for item in mod.test_items
        ]
        redacted.append(mod.model_copy(update={"test_items": items}))
    return redacted


def _resolve_focus_dimensions(request: LearningPathGenerateRequest) -> list[str]:
    """Order weakest focus dimensions deterministically from scores, weak list, and mistakes."""
    ordered: list[str] = []

    if request.dimension_scores:
        normalized_scores = sorted(
            (
                (normalize_dimension_key(k), float(v))
                for k, v in request.dimension_scores.items()
                if normalize_dimension_key(k) in _VALID_RUBRIC_DIMS
            ),
            key=lambda kv: kv[1],
        )
        for dim, _ in normalized_scores:
            if dim not in ordered:
                ordered.append(dim)

    for raw_dim in request.weak_dimensions:
        dim = normalize_dimension_key(raw_dim)
        if dim in _VALID_RUBRIC_DIMS and dim not in ordered:
            ordered.append(dim)

    for code in request.recurring_mistakes:
        for dim in _MISTAKE_TO_DIMS.get(code, []):
            if dim not in ordered:
                ordered.append(dim)

    for default_dim in ("action", "result", "situation", "task"):
        if default_dim not in ordered:
            ordered.append(default_dim)

    return ordered[: request.max_modules]


class LearningPathService:
    """Generates personalized Learning Paths and grades test submissions on real data."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._extractor = STARExtractorService(llm_client=llm_client, settings=settings)

    def _metadata(self, rubric_version: str, prompt_version: str | None) -> FeatureMetadata:
        return FeatureMetadata(
            model=self._llm_client.model_name,
            prompt_version=prompt_version,
            rubric_version=rubric_version,
            extractor_version=self._settings.extractor_version,
        )

    async def generate(
        self, request: LearningPathGenerateRequest
    ) -> LearningPathGenerateResponse:
        """Generate a tailored Learning Path with testable modules and signed answer keys.

        Strictly LLM-driven (ADR-015): raises LLMError/LLMMalformedOutputError on failure
        without falling back to static question bank or hardcoded modules.
        """
        rubric = load_rubric(self._settings.rubric_version)
        focus_dims = _resolve_focus_dimensions(request)
        context_payload = {
            "target_role": request.target_role,
            "experience_level": request.experience_level,
            "focus_dimensions": focus_dims,
            "dimension_scores": request.dimension_scores,
            "recurring_mistakes": request.recurring_mistakes,
            "max_modules": request.max_modules,
            "questions_per_module": request.questions_per_module,
            "include_test_types": list(dict.fromkeys(request.include_test_types)),
        }
        prompt = build_learning_path_prompt(
            language=request.language,
            target_role=request.target_role,
            experience_level=request.experience_level,
            max_modules=request.max_modules,
            questions_per_module=request.questions_per_module,
            allowed_test_types=", ".join(dict.fromkeys(request.include_test_types)),
            learning_context_json=json.dumps(context_payload, ensure_ascii=False),
            prompt_version=self._settings.learning_path_prompt_version,
        )

        allowed_types = set(request.include_test_types)

        raw = await self._llm_client.generate_json(
            prompt=prompt, system_prompt=_LP_SYSTEM_PROMPT
        )
        parsed = _normalize_raw_lp_payload(raw, default_difficulty=request.experience_level)
        valid_modules: list[LearningPathModule] = []
        for mod_idx, mod in enumerate(parsed.modules[: request.max_modules]):
            filtered_items: list[LearningPathTestItem] = []
            for item in mod.test_items:
                if item.test_type not in allowed_types:
                    continue
                if (
                    item.test_type in {"multiple_choice", "error_spotting"}
                    and not item.correct_option_id
                ):
                    continue
                filtered_items.append(item)
                if len(filtered_items) >= request.questions_per_module:
                    break
            if not filtered_items:
                continue
            valid_modules.append(
                mod.model_copy(
                    update={
                        "module_id": f"mod-{mod_idx + 1}",
                        "order": mod_idx + 1,
                        "test_items": filtered_items,
                    }
                )
            )

        if not valid_modules:
            raise LLMMalformedOutputError(
                "LLM did not return any valid learning path modules matching the requested test types."
            )

        modules = valid_modules
        summary = parsed.summary
        source: CoachingSource = "llm_validated"

        path_id = f"lp-{uuid4().hex[:10]}"
        answer_key_token = sign_answer_key_token(
            path_id=path_id,
            modules=modules,
            secret=_signing_secret(self._settings),
        )
        returned_modules = (
            _redact_modules_answer_keys(modules)
            if request.redact_answer_keys
            else modules
        )
        total_minutes = sum(m.estimated_minutes for m in returned_modules)

        return LearningPathGenerateResponse(
            request_id=request.request_id,
            path_id=path_id,
            target_role=request.target_role,
            experience_level=request.experience_level,
            language=request.language,
            summary=summary or "",
            focus_dimensions=focus_dims,
            estimated_total_minutes=total_minutes,
            modules=returned_modules,
            answer_key_token=answer_key_token,
            source=source,
            metadata=self._metadata(
                rubric.rubric_version, self._settings.learning_path_prompt_version
            ),
        )

    async def grade_test(
        self, request: LearningPathGradeRequest
    ) -> LearningPathGradeResponse:
        """Grade module test submissions strictly on actual submitted answers."""
        en = is_english(request.language)
        rubric = load_rubric(self._settings.rubric_version)
        verified_keys: dict[str, str] | None = None
        if request.answer_key_token:
            verified_keys = verify_answer_key_token(
                token=request.answer_key_token,
                path_id=request.path_id,
                module_id=request.module_id,
                secret=_signing_secret(self._settings),
            )

        submission_map = {sub.item_id: sub for sub in request.submissions}
        item_results: list[GradedTestItemResult] = []
        all_mistakes: list[MistakeItem] = []
        weak_dims: list[str] = []
        total_earned = 0.0
        total_max = 0
        verified_total = 0
        unverified_total = 0

        for item in request.items:
            total_max += item.points
            sub = submission_map.get(item.item_id)

            if sub is None:
                item_results.append(
                    GradedTestItemResult(
                        item_id=item.item_id,
                        test_type=item.test_type,
                        target_dimension=item.target_dimension,
                        earned_points=0.0,
                        max_points=item.points,
                        is_correct=False if item.test_type != "star_scenario" else None,
                        status="UNANSWERED",
                        feedback=(
                            "This question has not been answered."
                            if en
                            else "Soal ini belum dijawab."
                        ),
                    )
                )
                if item.target_dimension not in weak_dims:
                    weak_dims.append(item.target_dimension)
                continue

            if item.test_type in {"multiple_choice", "error_spotting"}:
                resolved_key = (
                    verified_keys.get(item.item_id)
                    if verified_keys is not None
                    else item.correct_option_id
                )
                if not resolved_key:
                    raise InvalidAnswerKeyTokenError(
                        f"Missing authoritative answer key for item '{item.item_id}'."
                    )

                selected = (sub.selected_option_id or "").strip().upper()
                expected = resolved_key.strip().upper()
                if not selected:
                    status = "UNANSWERED"
                    earned = 0.0
                    is_correct = False
                    feedback = (
                        "No option was selected."
                        if en
                        else "Belum ada opsi yang dipilih."
                    )
                elif selected == expected:
                    status = "CORRECT"
                    earned = float(item.points)
                    is_correct = True
                    feedback = (
                        f"Correct! {item.explanation}"
                        if en
                        else f"Benar! {item.explanation}"
                    )
                else:
                    status = "INCORRECT"
                    earned = 0.0
                    is_correct = False
                    feedback = (
                        f"Incorrect (correct answer: {expected}). {item.explanation}"
                        if en
                        else f"Kurang tepat (jawaban benar: {expected}). {item.explanation}"
                    )
                if not is_correct and item.target_dimension not in weak_dims:
                    weak_dims.append(item.target_dimension)
                total_earned += earned
                item_results.append(
                    GradedTestItemResult(
                        item_id=item.item_id,
                        test_type=item.test_type,
                        target_dimension=item.target_dimension,
                        earned_points=earned,
                        max_points=item.points,
                        is_correct=is_correct,
                        status=status,  # type: ignore[arg-type]
                        feedback=feedback,
                    )
                )
            else:
                answer_text = (sub.answer_text or "").strip()
                if not answer_text:
                    item_results.append(
                        GradedTestItemResult(
                            item_id=item.item_id,
                            test_type=item.test_type,
                            target_dimension=item.target_dimension,
                            earned_points=0.0,
                            max_points=item.points,
                            is_correct=None,
                            status="UNANSWERED",
                            feedback=(
                                "STAR scenario answer is empty."
                                if en
                                else "Jawaban skenario STAR belum diisi."
                            ),
                        )
                    )
                    if item.target_dimension not in weak_dims:
                        weak_dims.append(item.target_dimension)
                    continue

                extraction = await self._extractor.extract(
                    EvidenceExtractRequest(
                        request_id=request.request_id,
                        question_id=None,
                        question=item.prompt,
                        language=request.language,
                        transcript=answer_text,
                    )
                )
                v_c, u_c = count_quote_verification(extraction)
                verified_total += v_c
                unverified_total += u_c
                scoring = score_star_evidence(
                    extraction=extraction,
                    question_text=item.prompt,
                    transcript=answer_text,
                    rubric=rubric,
                    question_item=None,
                )
                mistakes = detect_mistakes(
                    extraction, scoring, answer_text, rubric, language=request.language
                )
                all_mistakes.extend(mistakes)

                verified_quotes = [
                    q
                    for dim_enum in (
                        RubricDimensionName.SITUATION,
                        RubricDimensionName.TASK,
                        RubricDimensionName.ACTION,
                        RubricDimensionName.RESULT,
                    )
                    for q in scoring.dimensions[dim_enum].verified_quotes
                ]

                if (
                    scoring.overall_status == OverallEvaluationStatus.SCORED
                    and scoring.overall_percentage is not None
                ):
                    earned = round(item.points * (scoring.overall_percentage / 100.0), 1)
                    status = "SCORED"
                    feedback = (
                        f"STAR answer scored {scoring.overall_percentage}/100 ({earned}/{item.points} pts)."
                        if en
                        else (
                            f"Jawaban STAR dinilai {scoring.overall_percentage}/100 "
                            f"({earned}/{item.points} poin)."
                        )
                    )
                    if scoring.overall_percentage < request.pass_threshold_score:
                        if item.target_dimension not in weak_dims:
                            weak_dims.append(item.target_dimension)
                else:
                    earned = 0.0
                    status = "INSUFFICIENT_EVIDENCE"
                    feedback = (
                        "Insufficient STAR evidence in the scenario response to award points."
                        if en
                        else "Bukti STAR pada jawaban skenario belum cukup untuk diberi skor penuh."
                    )
                    if item.target_dimension not in weak_dims:
                        weak_dims.append(item.target_dimension)

                total_earned += earned
                item_results.append(
                    GradedTestItemResult(
                        item_id=item.item_id,
                        test_type=item.test_type,
                        target_dimension=item.target_dimension,
                        earned_points=earned,
                        max_points=item.points,
                        is_correct=None,
                        status=status,  # type: ignore[arg-type]
                        feedback=feedback,
                        verified_quotes=verified_quotes,
                        mistakes=mistakes,
                    )
                )

        total_earned = round(total_earned, 1)
        score_pct = round((total_earned / total_max) * 100.0, 1) if total_max > 0 else 0.0
        passed = score_pct >= request.pass_threshold_score

        if passed:
            next_rec = (
                "Module passed! Proceed to the next module in your Learning Path or test yourself in a mock interview."
                if en
                else (
                    "Lulus modul ini! Lanjutkan ke modul berikutnya di Learning Path atau "
                    "uji langsung pada sesi simulasi wawancara."
                )
            )
        else:
            next_rec = (
                f"Score {score_pct}% is below pass threshold ({request.pass_threshold_score}%). "
                f"Review these dimensions: {', '.join(weak_dims) or 'STAR structure'}."
                if en
                else (
                    f"Skor {score_pct}% belum mencapai batas lulus ({request.pass_threshold_score}%). "
                    f"Ulangi latihan pada dimensi: {', '.join(weak_dims) or 'struktur STAR'}."
                )
            )

        return LearningPathGradeResponse(
            request_id=request.request_id,
            path_id=request.path_id,
            module_id=request.module_id,
            earned_points=total_earned,
            max_points=total_max,
            score_percentage=score_pct,
            passed=passed,
            pass_threshold_score=request.pass_threshold_score,
            item_results=item_results,
            weak_dimensions_remaining=weak_dims,
            detected_mistakes=all_mistakes,
            next_recommendation=next_rec,
            data_provenance=RealtimeDataProvenance(
                evaluated_at=datetime.now(timezone.utc),
                is_final=True,
                records_processed=len(request.items),
                verified_quotes_count=verified_total,
                unverified_quotes_discarded=unverified_total,
                grounded_only=True,
            ),
            metadata=self._metadata(rubric.rubric_version, self._settings.prompt_version),
        )
