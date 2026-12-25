"""Provider-agnostic OpenAI-compatible HTTP client for free/local LLMs."""

import asyncio
from weakref import WeakKeyDictionary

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

_POOL_LIMITS = httpx.Limits(
    max_keepalive_connections=20,
    max_connections=50,
    keepalive_expiry=60.0,
)
_SHARED_CLIENTS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[float, httpx.AsyncClient]
] = WeakKeyDictionary()


def get_shared_http_client(timeout_seconds: float) -> httpx.AsyncClient:
    """Return a pooled httpx.AsyncClient scoped to the running event loop and timeout."""
    loop = asyncio.get_running_loop()
    loop_clients = _SHARED_CLIENTS.get(loop)
    if loop_clients is None:
        loop_clients = {}
        _SHARED_CLIENTS[loop] = loop_clients

    client = loop_clients.get(timeout_seconds)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=timeout_seconds, limits=_POOL_LIMITS)
        loop_clients[timeout_seconds] = client
    return client


async def close_shared_http_clients() -> None:
    """Close and discard all pooled httpx.AsyncClient instances on the running event loop."""
    loop = asyncio.get_running_loop()
    loop_clients = _SHARED_CLIENTS.pop(loop, None)
    if not loop_clients:
        return
    for client in loop_clients.values():
        if not client.is_closed:
            await client.aclose()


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
        """Call chat/completions endpoint for STAR extraction."""
        return await self.generate_json(
            prompt=prompt,
            system_prompt=(
                "You are a strict STAR interview evidence extractor. "
                "Output valid JSON only."
            ),
        )

    async def generate_json(
        self, prompt: str, system_prompt: str | None = None
    ) -> str:
        """Call chat/completions endpoint and return raw JSON assistant content."""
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
                    "content": system_prompt
                    or "You are a strict assistant. Output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }

        url = f"{self._base_url}/chat/completions"
        max_attempts = 1 if self._transport is not None else 3
        response: httpx.Response | None = None
        for attempt in range(max_attempts):
            try:
                if self._transport is not None:
                    async with httpx.AsyncClient(
                        timeout=self._timeout_seconds,
                        transport=self._transport,
                    ) as client:
                        response = await client.post(url, headers=headers, json=payload)
                else:
                    client = get_shared_http_client(self._timeout_seconds)
                    response = await client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                logger.warning("LLM request timed out for provider=%s", self._provider)
                raise LLMTimeoutError("LLM provider request timed out.") from exc
            except httpx.HTTPError as exc:
                logger.warning("LLM transport error for provider=%s", self._provider)
                raise LLMProviderError("Unable to reach LLM provider.") from exc

            if response.status_code in {502, 503, 504} and attempt < max_attempts - 1:
                delay = 1.5 * (attempt + 1)
                logger.warning(
                    "Transient LLM HTTP %s for provider=%s; retrying in %.1fs (%d/%d)",
                    response.status_code,
                    self._provider,
                    delay,
                    attempt + 1,
                    max_attempts,
                )
                await asyncio.sleep(delay)
                continue
            break

        assert response is not None

        if response.status_code == 429:
            logger.warning("LLM rate limit reached for provider=%s", self._provider)
            raise LLMRateLimitError("LLM provider rate limit exceeded.")

        if response.status_code >= 400:
            safe_detail = self._extract_safe_error_detail(response)
            logger.warning(
                "LLM provider HTTP error provider=%s status=%s detail=%s",
                self._provider,
                response.status_code,
                safe_detail,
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

    def _extract_safe_error_detail(self, response: httpx.Response) -> str:
        """Extract a short provider error message without exposing API keys."""
        detail = ""
        try:
            err_json = response.json()
            if isinstance(err_json, list) and err_json:
                err_json = err_json[0]
            if isinstance(err_json, dict):
                err_obj = err_json.get("error", err_json)
                if isinstance(err_obj, dict):
                    detail = str(err_obj.get("message", ""))
                else:
                    detail = str(err_obj)
        except ValueError:
            detail = response.text

        detail = " ".join(detail.split())[:200]
        if self._api_key:
            detail = detail.replace(self._api_key, "[REDACTED]")
        return detail or "no_detail"


_PRODUCTION_ENVS = {"production", "prod", "staging"}


def create_llm_client(settings: Settings) -> LLMClient:
    """Instantiate an LLMClient based on runtime settings."""
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        if settings.app_env.strip().lower() in _PRODUCTION_ENVS:
            raise LLMProviderError(
                "Mock LLM provider is strictly forbidden in production/staging environments."
            )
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
