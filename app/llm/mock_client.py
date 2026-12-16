"""Deterministic mock LLM client for local development and automated tests."""

import json
import re
from collections.abc import Callable

from app.llm.base import LLMClient


class MockLLMClient(LLMClient):
    """Mock LLM client that avoids external API calls and costs."""

    def __init__(
        self,
        model: str = "mock/mock-star-extractor",
        response_text: str | None = None,
        error: Exception | None = None,
        responder: Callable[[str], str] | None = None,
    ) -> None:
        self._model = model
        self._response_text = response_text
        self._error = error
        self._responder = responder

    @property
    def model_name(self) -> str:
        """Return mock model identifier."""
        return self._model

    async def extract_star_evidence(self, prompt: str) -> str:
        """Return configured error, canned JSON, or verbatim heuristic extraction."""
        if self._error is not None:
            raise self._error
        if self._responder is not None:
            return self._responder(prompt)
        if self._response_text is not None:
            return self._response_text

        transcript = self._extract_transcript_block(prompt)
        return self._build_verbatim_mock_json(transcript)

    @staticmethod
    def _extract_transcript_block(prompt: str) -> str:
        """Pull raw transcript text from the prompt delimiter if present."""
        match = re.search(
            r"<TRANSCRIPT>\s*(.*?)\s*</TRANSCRIPT>",
            prompt,
            flags=re.DOTALL,
        )
        return match.group(1).strip() if match else prompt.strip()

    @staticmethod
    def _build_verbatim_mock_json(transcript: str) -> str:
        """Construct a conservative JSON response using verbatim transcript sentences."""
        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", transcript)
            if part.strip()
        ]
        cue_rules = {
            "situation": ("ketika", "saat", "mengalami", "masalah", "konflik", "terlambat"),
            "task": ("tugas", "tanggung jawab", "diminta", "target", "peran"),
            "action": ("saya ", "membagi", "mengatur", "membuat", "berdiskusi", "menyusun"),
            "result": ("hasil", "akhirnya", "selesai", "berhasil", "meningkat", "dampak"),
        }

        dimensions: dict[str, dict[str, object]] = {}
        for dim, cues in cue_rules.items():
            matched = [
                {"text": s, "quote": s}
                for s in sentences
                if any(cue in s.casefold() for cue in cues)
            ]
            missing = (
                []
                if matched
                else [f"Bukti eksplisit untuk dimensi {dim} belum ditemukan pada transkrip."]
            )
            dimensions[dim] = {
                "evidence": matched,
                "missing_information": missing,
            }

        payload = {
            "summary": "Ekstraksi mock berbasis kalimat eksplisit dari transkrip.",
            "dimensions": dimensions,
        }
        return json.dumps(payload, ensure_ascii=False)
