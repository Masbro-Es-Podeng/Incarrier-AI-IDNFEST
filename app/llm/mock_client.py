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
        feedback_response_text: str | None = None,
    ) -> None:
        self._model = model
        self._response_text = response_text
        self._error = error
        self._responder = responder
        self._feedback_response_text = feedback_response_text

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
        if "SCORING_SUMMARY:" in prompt:
            if self._feedback_response_text is not None:
                return self._feedback_response_text
            return self._build_mock_feedback_json(prompt)
        if self._response_text is not None:
            return self._response_text

        transcript = self._extract_transcript_block(prompt)
        return self._build_verbatim_mock_json(transcript)

    async def generate_json(
        self, prompt: str, system_prompt: str | None = None
    ) -> str:
        """Route structured JSON mock generation for extraction or feedback."""
        return await self.extract_star_evidence(prompt)

    @staticmethod
    def _build_mock_feedback_json(prompt: str) -> str:
        """Build a grounded mock feedback JSON from verified quotes in prompt."""
        quotes_match = re.search(
            r"VERIFIED_QUOTES:\s*(.*?)\s*MISSING_INFORMATION:",
            prompt,
            flags=re.DOTALL,
        )
        first_quote = ""
        if quotes_match:
            for line in quotes_match.group(1).splitlines():
                cleaned = line.strip().lstrip("- ").strip()
                if cleaned and cleaned != "(tidak ada)":
                    first_quote = cleaned
                    break

        strengths = (
            [f'Anda sudah menyampaikan bukti konkret seperti "{first_quote}".']
            if first_quote
            else []
        )
        return json.dumps(
            {
                "summary": "Ringkasan latihan disusun berdasarkan bukti terverifikasi dari jawaban Anda.",
                "strengths": strengths,
                "improvement_actions": [
                    "Tambahkan rincian peran pribadi dan hasil atau pembelajaran akhir secara eksplisit pada latihan berikutnya."
                ],
                "closing_note": "Rina di sini membantu simulasi latihan Anda—terus ulangi langkah STAR agar makin terstruktur.",
            },
            ensure_ascii=False,
        )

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
