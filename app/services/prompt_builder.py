"""Prompt template loading, light whitespace normalization, and prompt assembly."""

import re
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def normalize_whitespace(text: str) -> str:
    """Normalize repeated spaces and blank lines without altering meaning or content."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    collapsed = "\n".join(line for line in lines if line)
    return collapsed.strip()


def load_prompt_template(
    prompt_version: str, prompts_dir: Path = PROMPTS_DIR
) -> str:
    """Load a versioned prompt template file safely from the prompts directory."""
    if not _SAFE_VERSION_RE.match(prompt_version):
        raise ValueError(f"Invalid prompt version identifier: {prompt_version!r}")

    template_path = prompts_dir / f"{prompt_version}.txt"
    if not template_path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {template_path.name}")

    return template_path.read_text(encoding="utf-8")


def _neutralize_delimiters(text: str) -> str:
    """Prevent untrusted transcript text from closing XML-like prompt delimiters."""
    return text.replace("</TRANSCRIPT>", "[/TRANSCRIPT]").replace(
        "<TRANSCRIPT>", "[TRANSCRIPT]"
    )


def build_star_prompt(
    question: str,
    transcript: str,
    language: str,
    prompt_version: str,
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble the STAR extraction prompt with normalized inputs."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    clean_question = normalize_whitespace(question)
    clean_transcript = _neutralize_delimiters(normalize_whitespace(transcript))
    clean_language = normalize_whitespace(language)

    return (
        template.replace("{{question}}", clean_question)
        .replace("{{language}}", clean_language)
        .replace("{{transcript}}", clean_transcript)
    )


def build_feedback_prompt(
    question: str,
    scoring_summary: str,
    verified_quotes: str,
    missing_information: str,
    suggested_probe: str,
    prompt_version: str = "feedback_writer_v1",
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble the grounded feedback writer prompt from deterministic evaluation data."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    return (
        template.replace("{{question}}", normalize_whitespace(question))
        .replace("{{scoring_summary}}", scoring_summary)
        .replace("{{verified_quotes}}", verified_quotes)
        .replace("{{missing_information}}", missing_information)
        .replace("{{suggested_probe}}", suggested_probe)
    )


def build_adaptive_question_prompt(
    locale: str,
    current_question_count: int,
    max_questions: int,
    interview_context_json: str,
    candidate_profile_json: str,
    conversation_history_json: str,
    prompt_version: str = "adaptive_next_question_v1",
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble adaptive single-turn question generation prompt."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    return (
        template.replace("{{locale}}", normalize_whitespace(locale))
        .replace("{{current_question_count}}", str(current_question_count))
        .replace("{{max_questions}}", str(max_questions))
        .replace("{{interview_context}}", interview_context_json)
        .replace("{{candidate_profile}}", candidate_profile_json)
        .replace("{{conversation_history}}", _neutralize_delimiters(conversation_history_json))
    )


def build_session_report_prompt(
    locale: str,
    session_context_json: str,
    turns_summary_json: str,
    prompt_version: str = "session_report_v1",
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble session-level interview report prompt."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    return (
        template.replace("{{locale}}", normalize_whitespace(locale))
        .replace("{{session_context}}", session_context_json)
        .replace("{{turns_summary}}", _neutralize_delimiters(turns_summary_json))
    )


def build_coaching_prompt(
    mode: str,
    language: str,
    target_role: str,
    style: str,
    user_question: str,
    grounded_data_json: str,
    prompt_version: str = "coaching_assistant_v1",
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble coaching assistant prompt for review, summary, or instructor modes."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    clean_user_q = _neutralize_delimiters(normalize_whitespace(user_question)) if user_question else "(tidak ada)"
    return (
        template.replace("{{mode}}", normalize_whitespace(mode))
        .replace("{{language}}", normalize_whitespace(language))
        .replace("{{target_role}}", normalize_whitespace(target_role))
        .replace("{{style}}", normalize_whitespace(style))
        .replace("{{user_question}}", clean_user_q)
        .replace("{{grounded_data_json}}", _neutralize_delimiters(grounded_data_json))
    )


def build_learning_path_prompt(
    language: str,
    target_role: str,
    experience_level: str,
    max_modules: int,
    questions_per_module: int,
    allowed_test_types: str,
    learning_context_json: str,
    prompt_version: str = "learning_path_test_v1",
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Assemble adaptive learning path and test generator prompt."""
    template = load_prompt_template(prompt_version, prompts_dir=prompts_dir)
    return (
        template.replace("{{language}}", normalize_whitespace(language))
        .replace("{{target_role}}", normalize_whitespace(target_role))
        .replace("{{experience_level}}", normalize_whitespace(experience_level))
        .replace("{{max_modules}}", str(max_modules))
        .replace("{{questions_per_module}}", str(questions_per_module))
        .replace("{{allowed_test_types}}", normalize_whitespace(allowed_test_types))
        .replace("{{learning_context_json}}", _neutralize_delimiters(learning_context_json))
    )
