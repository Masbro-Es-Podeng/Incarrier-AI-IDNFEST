"""Provider-agnostic OpenAI-compatible HTTP client for free/local LLMs."""

import httpx

from app.core.config import Settings
from app.core.logging import setup_logging
from app.llm.base import (
    LLMClient,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.mock_client import MockLLMClient

logger = setup_logging()

DEFAULT_PROVIDER_BASE_URLS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}


class OpenAICompatibleLLMClient(LLMClient):
    """HTTP adapter for free-tier or local OpenAI-compatible chat endpoints."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def model_name(self) -> str:
        """Return normalized provider/model identifier."""
        return f"{self._provider}/{self._model}"

    async def extract_star_evidence(self, prompt: str) -> str:
        """Call chat/completions endpoint and return raw assistant content."""
        if not self._base_url:
            raise LLMProviderError(
                f"Base URL is not configured for provider '{self._provider}'."
            )

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict STAR interview evidence extractor. Output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }

        url = f"{self._base_url}/chat/completions"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            logger.warning("LLM request timed out for provider=%s", self._provider)
            raise LLMTimeoutError("LLM provider request timed out.") from exc
        except httpx.HTTPError as exc:
            logger.warning("LLM transport error for provider=%s", self._provider)
            raise LLMProviderError("Unable to reach LLM provider.") from exc

        if response.status_code == 429:
            logger.warning("LLM rate limit reached for provider=%s", self._provider)
            raise LLMRateLimitError("LLM provider rate limit exceeded.")

        if response.status_code >= 400:
            logger.warning(
                "LLM provider HTTP error provider=%s status=%s",
                self._provider,
                response.status_code,
            )
            raise LLMProviderError(
                f"LLM provider returned error status {response.status_code}."
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "LLM provider response did not contain expected chat completion content."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError("LLM provider returned empty content.")

        return content


def create_llm_client(settings: Settings) -> LLMClient:
    """Instantiate an LLMClient based on runtime settings."""
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        return MockLLMClient(model=f"mock/{settings.llm_model}")

    base_url = settings.llm_base_url.strip() or DEFAULT_PROVIDER_BASE_URLS.get(
        provider, ""
    )
    api_key = settings.llm_api_key.get_secret_value().strip()
    if provider in {"groq", "gemini", "openai_compatible"} and not api_key:
        raise LLMProviderError(
            f"LLM_API_KEY is required when LLM_PROVIDER='{provider}'."
        )

    return OpenAICompatibleLLMClient(
        provider=provider,
        model=settings.llm_model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
    )
