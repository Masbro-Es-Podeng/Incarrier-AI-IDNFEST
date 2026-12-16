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
