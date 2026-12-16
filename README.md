# INKARIER — STAR Evidence Extractor

Internal Python FastAPI service for extracting, verifying, and classifying STAR (`Situation`, `Task`, `Action`, `Result`) evidence from interview transcripts in Bahasa Indonesia.

## API Contract (Phase 5)

### `GET /health`

```json
{
  "status": "ok",
  "service": "inkarier-ai"
}
```

### `POST /internal/ai/v1/evidence/extract`

**Optional Headers:**
- `X-Request-ID`: fallback tracing ID jika `request_id` di body kosong.
- `X-Internal-API-Key`: wajib jika `INTERNAL_API_KEY` diset di `.env`.

**Contoh Request:**

```json
{
  "request_id": "req-001",
  "question_id": "q-001",
  "question": "Ceritakan pengalaman ketika Anda menyelesaikan konflik dalam tim.",
  "language": "id",
  "transcript": "Pada proyek kuliah, tim saya mengalami konflik pembagian tugas. Saya diminta menjadi koordinator. Saya membuat daftar pembagian tugas baru.",
  "options": {
    "include_summary": true
  }
}
```

**Contoh Response (`200 OK`):**

```json
{
  "request_id": "req-001",
  "status": "completed",
  "summary": "Kandidat menjelaskan konflik tim dan langkah koordinasi.",
  "dimensions": {
    "situation": {
      "status": "SUPPORTED",
      "evidence": [
        {
          "text": "Tim mengalami konflik pembagian tugas.",
          "quote": "tim saya mengalami konflik pembagian tugas",
          "source_start": 20,
          "source_end": 62,
          "verified": true,
          "confidence": null
        }
      ],
      "missing_information": []
    },
    "task": {
      "status": "SUPPORTED",
      "evidence": [
        {
          "text": "Kandidat bertugas mengoordinasi tim.",
          "quote": "Saya diminta menjadi koordinator",
          "source_start": 64,
          "source_end": 96,
          "verified": true,
          "confidence": null
        }
      ],
      "missing_information": []
    },
    "action": {
      "status": "SUPPORTED",
      "evidence": [
        {
          "text": "Kandidat menyusun pembagian ulang tugas.",
          "quote": "Saya membuat daftar pembagian tugas baru",
          "source_start": 98,
          "source_end": 138,
          "verified": true,
          "confidence": null
        }
      ],
      "missing_information": []
    },
    "result": {
      "status": "INSUFFICIENT_EVIDENCE",
      "evidence": [],
      "missing_information": [
        "Dampak atau hasil akhir setelah tindakan belum dijelaskan."
      ]
    }
  },
  "validation": {
    "all_quotes_verified": true,
    "warnings": []
  },
  "metadata": {
    "model": "mock/mock-star-extractor",
    "prompt_version": "star_extraction_v1",
    "extractor_version": "0.1.0"
  }
}
```

**Contoh Error Response (`401` / `422` / `502` / `503`):**

```json
{
  "error": {
    "code": "LLM_PROVIDER_ERROR",
    "message": "Evidence extraction provider is temporarily unavailable.",
    "request_id": "req-001"
  }
}
```

### Contoh Pemanggilan dari Backend Hono.js

```ts
const controller = new AbortController();
const timeout = setTimeout(() => controller.abort(), 35_000);

try {
  const res = await fetch(`${process.env.AI_SERVICE_URL}/internal/ai/v1/evidence/extract`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Request-ID": requestId,
      ...(process.env.AI_INTERNAL_API_KEY
        ? { "X-Internal-API-Key": process.env.AI_INTERNAL_API_KEY }
        : {}),
    },
    body: JSON.stringify({
      request_id: requestId,
      question_id: questionId,
      question,
      language: "id",
      transcript,
      options: { include_summary: true },
    }),
    signal: controller.signal,
  });

  const data = await res.json();
  if (!res.ok) {
    // Bentuk error konsisten: data.error.code, data.error.message, data.error.request_id
    throw new Error(data?.error?.code ?? "AI_SERVICE_ERROR");
  }
  return data;
} finally {
  clearTimeout(timeout);
}
```
