"""Abstract LLM client interface and controlled exception hierarchy."""

from abc import ABC, abstractmethod


class LLMError(Exception):
    """Base error raised by LLM client implementations."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""


class LLMRateLimitError(LLMError):
    """Raised when an upstream LLM provider returns HTTP 429."""


class LLMProviderError(LLMError):
    """Raised when an upstream LLM provider fails or is unreachable."""


class LLMMalformedOutputError(LLMError):
    """Raised when LLM output cannot be parsed or fails schema validation."""


class LLMClient(ABC):
    """Vendor-agnostic interface for STAR evidence extraction calls."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return provider/model identifier for response metadata."""

    @abstractmethod
    async def extract_star_evidence(self, prompt: str) -> str:
        """Send extraction prompt to the LLM and return raw response text."""

    async def generate_json(
        self, prompt: str, system_prompt: str | None = None
    ) -> str:
        """Send a structured JSON prompt to the LLM and return raw response text."""
        return await self.extract_star_evidence(prompt)
