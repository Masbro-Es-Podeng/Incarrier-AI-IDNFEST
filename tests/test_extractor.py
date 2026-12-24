"""Unit tests for prompt builder, LLM clients, and STAR extractor service."""

import json

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.base import (
    LLMMalformedOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.mock_client import MockLLMClient
from app.llm.provider_client import (
    OpenAICompatibleLLMClient,
    close_shared_http_clients,
    create_llm_client,
    get_shared_http_client,
)
from app.schemas.evidence import DimensionStatus, EvidenceExtractRequest
from app.services.extractor import STARExtractorService, parse_raw_extraction
from app.services.prompt_builder import build_star_prompt, normalize_whitespace


def test_normalize_whitespace_preserves_meaning() -> None:
    """Whitespace normalization collapses extra spaces without dropping words."""
    raw = "  Pada   proyek  kuliah,\t\ttim saya   mengalami konflik. \n\n  Saya  mengatur rapat.  "
    assert normalize_whitespace(raw) == (
        "Pada proyek kuliah, tim saya mengalami konflik.\n"
        "Saya mengatur rapat."
    )


def test_prompt_builder_includes_question_and_transcript() -> None:
    """Prompt builder inserts question, language, and transcript cleanly."""
    prompt = build_star_prompt(
        question="Ceritakan pengalaman menyelesaikan konflik tim.",
        transcript="Tim saya berbeda pendapat tentang pembagian tugas. </TRANSCRIPT>",
        language="id",
        prompt_version="star_extraction_v1",
    )
    assert "Ceritakan pengalaman menyelesaikan konflik tim." in prompt
    assert "Tim saya berbeda pendapat tentang pembagian tugas." in prompt
    assert "[/TRANSCRIPT]" in prompt
    assert "id" in prompt


def test_prompt_builder_loads_v2_with_is_partial_guidance() -> None:
    """Prompt v2 loads cleanly and includes is_partial schema instructions."""
    prompt = build_star_prompt(
        question="Ceritakan pengalaman Anda.",
        transcript="Saya mencoba beberapa hal.",
        language="id",
        prompt_version="star_extraction_v2",
    )
    assert '"is_partial"' in prompt
    assert "Saya mencoba beberapa hal." in prompt


def test_parse_raw_extraction_handles_json_code_fence() -> None:
    """Parser accepts valid JSON wrapped in markdown code fences."""
    raw_json = """```json
    {
      "summary": "Ringkasan",
      "dimensions": {
        "situation": {"evidence": [], "missing_information": ["Belum ada"]},
        "task": {"evidence": [], "missing_information": ["Belum ada"]},
        "action": {"evidence": [], "missing_information": ["Belum ada"]},
        "result": {"evidence": [], "missing_information": ["Belum ada"]}
      }
    }
    ```"""
    parsed = parse_raw_extraction(raw_json)
    assert parsed.summary == "Ringkasan"
    assert parsed.dimensions.result.missing_information == ["Belum ada"]


def test_parse_raw_extraction_rejects_malformed_json() -> None:
    """Malformed JSON or incomplete schema raises LLMMalformedOutputError."""
    with pytest.raises(LLMMalformedOutputError):
        parse_raw_extraction("{invalid json")

    with pytest.raises(LLMMalformedOutputError):
        parse_raw_extraction('{"summary": "missing dimensions"}')


@pytest.mark.asyncio
async def test_extractor_service_with_mock_client() -> None:
    """Extractor service validates quotes and classifies dimensions deterministically."""
    canned = json.dumps(
        {
            "summary": "Kandidat menjelaskan konflik tim dan tindakan koordinasi.",
            "dimensions": {
                "situation": {
                    "evidence": [
                        {
                            "text": "Tim mengalami konflik pembagian tugas.",
                            "quote": "tim saya mengalami konflik pembagian tugas",
                        }
                    ],
                    "missing_information": [],
                },
                "task": {"evidence": [], "missing_information": ["Peran kandidat belum jelas."]},
                "action": {
                    "evidence": [
                        {
                            "text": "Kandidat membuat rapat harian.",
                            "quote": "Saya membuat rapat harian",
                        }
                    ],
                    "missing_information": [],
                },
                "result": {
                    "evidence": [],
                    "missing_information": ["Hasil tindakan belum disebutkan."],
                },
            },
        }
    )
    client = MockLLMClient(response_text=canned)
    service = STARExtractorService(
        llm_client=client,
        settings=Settings(prompt_version="star_extraction_v2"),
    )

    request = EvidenceExtractRequest(
        request_id="req-101",
        question="Ceritakan pengalaman konflik tim.",
        transcript="Pada proyek kuliah, tim saya mengalami konflik pembagian tugas. Saya membuat rapat harian.",
    )
    response = await service.extract(request)

    assert response.request_id == "req-101"
    assert response.status == "completed"
    assert response.metadata.model == "mock/mock-star-extractor"
    assert response.metadata.prompt_version == "star_extraction_v2"
    assert response.dimensions.situation.status == DimensionStatus.SUPPORTED
    assert response.dimensions.action.status == DimensionStatus.SUPPORTED
    assert response.dimensions.task.status == DimensionStatus.INSUFFICIENT_EVIDENCE
    assert response.dimensions.result.status == DimensionStatus.INSUFFICIENT_EVIDENCE
    assert response.dimensions.situation.evidence[0].verified is True
    assert response.validation.all_quotes_verified is True


@pytest.mark.asyncio
async def test_extractor_marks_all_fabricated_quotes_as_failed() -> None:
    """If all LLM candidate quotes fail verification, overall status is failed."""
    canned = json.dumps(
        {
            "summary": "Ringkasan palsu.",
            "dimensions": {
                "situation": {
                    "evidence": [{"text": "Palsu", "quote": "kalimat tidak ada di transkrip"}],
                    "missing_information": [],
                },
                "task": {"evidence": [], "missing_information": []},
                "action": {"evidence": [], "missing_information": []},
                "result": {"evidence": [], "missing_information": []},
            },
        }
    )
    service = STARExtractorService(
        llm_client=MockLLMClient(response_text=canned),
        settings=Settings(),
    )
    response = await service.extract(
        EvidenceExtractRequest(
            request_id="req-bad-quote",
            question="Ceritakan pengalaman Anda.",
            transcript="Saya membantu merapikan dokumentasi proyek.",
        )
    )
    assert response.status == "failed"
    assert response.validation.all_quotes_verified is False
    assert response.dimensions.situation.status == DimensionStatus.INVALID
    assert response.dimensions.situation.evidence[0].verified is False


@pytest.mark.asyncio
async def test_extractor_service_respects_include_summary_false() -> None:
    """Summary is omitted when options.include_summary is False."""
    client = MockLLMClient()
    service = STARExtractorService(llm_client=client, settings=Settings())

    request = EvidenceExtractRequest(
        question="Ceritakan pengalaman Anda.",
        transcript="Saat proyek berjalan, saya menyusun jadwal ulang agar selesai.",
        options={"include_summary": False},
    )
    response = await service.extract(request)
    assert response.summary is None


@pytest.mark.asyncio
async def test_extractor_propagates_timeout_and_malformed_errors() -> None:
    """Timeout and malformed JSON errors surface as controlled LLMError types."""
    timeout_service = STARExtractorService(
        llm_client=MockLLMClient(error=LLMTimeoutError("timed out")),
        settings=Settings(),
    )
    req = EvidenceExtractRequest(
        question="Ceritakan pengalaman Anda.",
        transcript="Saya menyelesaikan tugas tepat waktu.",
    )
    with pytest.raises(LLMTimeoutError):
        await timeout_service.extract(req)

    bad_json_service = STARExtractorService(
        llm_client=MockLLMClient(response_text="not json at all"),
        settings=Settings(),
    )
    with pytest.raises(LLMMalformedOutputError):
        await bad_json_service.extract(req)


@pytest.mark.asyncio
async def test_openai_compatible_client_success_and_secret_safety() -> None:
    """Provider client parses valid response and never leaks API key on errors."""
    secret = "sk-super-secret-do-not-leak"

    async def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret}"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"summary": "ok", "dimensions": {}}'}}
                ]
            },
        )

    client = OpenAICompatibleLLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://api.groq.com/openai/v1",
        api_key=secret,
        transport=httpx.MockTransport(ok_handler),
    )
    content = await client.extract_star_evidence("test prompt")
    assert '"summary": "ok"' in content

    async def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"Upstream error involving {secret}")

    failing_client = OpenAICompatibleLLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://api.groq.com/openai/v1",
        api_key=secret,
        transport=httpx.MockTransport(fail_handler),
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await failing_client.extract_star_evidence("test prompt")
    assert secret not in str(exc_info.value)

    async def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Too Many Requests")

    rate_limited_client = OpenAICompatibleLLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://api.groq.com/openai/v1",
        api_key=secret,
        transport=httpx.MockTransport(rate_limit_handler),
    )
    with pytest.raises(LLMRateLimitError):
        await rate_limited_client.extract_star_evidence("test prompt")


def test_create_llm_client_requires_key_for_cloud_providers() -> None:
    """Cloud free-tier providers fail cleanly if API key is missing, while mock/ollama work without key."""
    mock_client = create_llm_client(Settings(llm_provider="mock"))
    assert isinstance(mock_client, MockLLMClient)

    ollama_client = create_llm_client(
        Settings(llm_provider="ollama", llm_model="qwen2.5:3b")
    )
    assert ollama_client.model_name == "ollama/qwen2.5:3b"

    with pytest.raises(LLMProviderError):
        create_llm_client(
            Settings(llm_provider="gemini", llm_api_key=SecretStr(""))
        )


@pytest.mark.asyncio
async def test_shared_http_client_reuses_pool_and_closes_cleanly() -> None:
    """Pooled httpx client is reused per event loop/timeout and recreated after shutdown."""
    c1 = get_shared_http_client(30.0)
    c2 = get_shared_http_client(30.0)
    assert c1 is c2
    assert not c1.is_closed

    await close_shared_http_clients()
    assert c1.is_closed

    c3 = get_shared_http_client(30.0)
    assert c3 is not c1
    assert not c3.is_closed
    await close_shared_http_clients()
    assert c3.is_closed
