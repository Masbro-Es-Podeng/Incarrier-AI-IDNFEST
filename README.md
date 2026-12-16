# INKARIER — STAR Evidence Extractor

Internal Python **FastAPI** AI service untuk mengekstrak bukti wawancara berbasis kerangka **STAR** (`Situation`, `Task`, `Action`, `Result`) dari transkrip jawaban kandidat, memverifikasi kutipan terhadap transkrip asli, dan mengembalikan status kecukupan bukti secara deterministik dalam format JSON terstruktur.

> **Batas tanggung jawab:** Service ini hanya mengekstrak dan memvalidasi bukti STAR. Penentuan skor akhir kandidat, penyimpanan database, dan orkestrasi sesi tetap menjadi tanggung jawab backend utama (Hono.js).

---

## 1. Struktur Proyek

```text
.
├── app/
│   ├── main.py                      # Entrypoint FastAPI, /health, error handlers
│   ├── api/routes/evidence.py       # POST /internal/ai/v1/evidence/extract
│   ├── core/
│   │   ├── config.py                # Konfigurasi pydantic-settings (.env)
│   │   └── logging.py               # Logging aman (tanpa isi transkrip/secret)
│   ├── schemas/evidence.py          # Request, response, error, dan raw LLM schemas
│   ├── services/
│   │   ├── prompt_builder.py        # Normalisasi whitespace & perakitan prompt
│   │   ├── extractor.py             # Orkestrasi ekstraksi, parsing, validasi, status
│   │   ├── quote_validator.py       # Verifikasi substring verbatim & char offsets
│   │   └── status_classifier.py     # Klasifikasi deterministik SUPPORTED/PARTIAL/INSUFFICIENT_EVIDENCE/INVALID
│   └── llm/
│       ├── base.py                  # Interface LLMClient & exception hierarchy
│       ├── mock_client.py           # Mock client lokal tanpa biaya API
│       └── provider_client.py       # Adapter OpenAI-compatible (Ollama/Groq/Gemini)
├── prompts/
│   └── star_extraction_v1.txt       # Prompt STAR versi 1 + batas untrusted transcript
├── dataset/
│   ├── sample_answers.json          # 12 contoh jawaban interview beragam
│   └── annotations.json             # Skema dan anotasi acuan manusia
├── scripts/
│   └── evaluate_samples.py          # Smoke evaluator (quote validity & status agreement)
├── tests/
│   ├── test_schemas.py
│   ├── test_health.py
│   ├── test_quote_validator.py
│   ├── test_status_classifier.py
│   ├── test_extractor.py
│   ├── test_api.py
│   └── test_evaluation_smoke.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 2. Instalasi & Setup Lokal

Prasyarat: **Python 3.11+** (diuji pada Python 3.13.5).

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

---

## 3. Konfigurasi (`.env`)

Salin `.env.example` menjadi `.env` (file `.env` sudah masuk `.gitignore` dan **tidak boleh** di-commit).

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `APP_ENV` | `development` | Lingkungan aplikasi |
| `APP_NAME` | `inkarier-ai` | Nama service pada `/health` |
| `LOG_LEVEL` | `INFO` | Level logging |
| `LLM_PROVIDER` | `mock` | Pilihan gratis: `mock`, `ollama`, `groq`, `gemini`, atau `openai_compatible` |
| `LLM_MODEL` | `mock-star-extractor` | Nama model pada provider |
| `LLM_API_KEY` | *(kosong)* | Wajib untuk `groq`, `gemini`, `openai_compatible`; kosongkan untuk `mock`/`ollama` |
| `LLM_BASE_URL` | *(opsional)* | Override base URL OpenAI-compatible |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout pemanggilan HTTP ke provider LLM |
| `EXTRACTOR_VERSION` | `0.1.0` | Versi service pada `metadata` |
| `PROMPT_VERSION` | `star_extraction_v1` | Nama file prompt di folder `prompts/` |
| `MAX_TRANSCRIPT_CHARS` | `12000` | Batas panjang maksimal karakter transkrip |
| `INTERNAL_API_KEY` | *(kosong)* | Opsional; jika diisi, request wajib mengirim header `X-Internal-API-Key` |

### Contoh Pengaturan Provider Gratis

- **Mode pengembangan/test tanpa internet (`mock`):**
  ```env
  LLM_PROVIDER=mock
  LLM_MODEL=mock-star-extractor
  ```
- **Ollama lokal (CPU/gratis, tanpa API key):**
  ```env
  LLM_PROVIDER=ollama
  LLM_MODEL=qwen2.5:3b
  LLM_BASE_URL=http://localhost:11434/v1
  ```
- **Groq free tier:**
  ```env
  LLM_PROVIDER=groq
  LLM_MODEL=llama-3.1-8b-instant
  LLM_API_KEY=your_groq_api_key
  ```
- **Gemini free tier (OpenAI-compatible endpoint):**
  ```env
  LLM_PROVIDER=gemini
  LLM_MODEL=gemini-2.5-flash
  LLM_API_KEY=your_gemini_api_key
  ```

---

## 4. Menjalankan Service, Test, dan Evaluasi

### Jalankan API Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Dokumentasi Swagger tersedia di `http://localhost:8000/docs`.

### Jalankan Test Suite

```bash
pytest -v
```

### Jalankan Smoke Evaluation Dataset

```bash
python -m scripts.evaluate_samples
```

---

## 5. Kontrak API

### `GET /health`

Response `200 OK`:

```json
{
  "status": "ok",
  "service": "inkarier-ai"
}
```

### `POST /internal/ai/v1/evidence/extract`

**Header opsional:**
- `X-Request-ID`: fallback ID pelacakan bila `request_id` di body kosong.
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

**Status HTTP Error Konsisten:**
- `401` (`UNAUTHORIZED`): header `X-Internal-API-Key` tidak valid/hilang saat `INTERNAL_API_KEY` aktif.
- `422` (`VALIDATION_ERROR`): field wajib kosong atau panjang transkrip melebihi `MAX_TRANSCRIPT_CHARS`.
- `502` (`LLM_MALFORMED_OUTPUT` / `LLM_PROVIDER_ERROR`): output model bukan JSON valid/sesuai schema atau provider upstream error.
- `503` (`LLM_TIMEOUT` / `LLM_RATE_LIMIT`): provider timeout atau terkena rate limit.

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
    throw new Error(data?.error?.code ?? "AI_SERVICE_ERROR");
  }
  return data;
} finally {
  clearTimeout(timeout);
}
```

---

## 6. Keterbatasan Saat Ini & Pekerjaan Berikutnya

### Keterbatasan yang Diketahui
1. **Belum tervalidasi dengan LLM nyata pada skala besar:** Smoke test saat ini memakai `MockLLMClient` pada 12 contoh jawaban (`dataset/sample_answers.json`). Jangan mengklaim akurasi produksi sebelum dievaluasi memakai LLM nyata dan diulas oleh minimal 2 annotator manusia.
2. **Bahasa Indonesia informal & variasi transkrip STT:** Transkrip hasil STT di dunia nyata dapat mengandung salah eja, pengulangan kata, atau singkatan informal yang belum dicakup oleh pencocokan substring berbasis whitespace + `casefold`.
3. **Belum termasuk scoring akhir & STT:** Sesuai cakupan MVP, service ini belum menghitung skor rubrik STAR 0–4 maupun memproses file audio mentah.
4. **Dimensi `task` berbasis kata ganti tim (`"kami"`):** Aturan deterministik saat ini baru menurunkan status `action` berbasis `"kami"`/`"kita"` menjadi `PARTIAL`; dimensi `task` masih bergantung pada flag `is_partial` dari LLM.

### Pekerjaan Berikutnya
1. Sinkronkan kontrak & `INTERNAL_API_KEY` langsung dengan route pemanggil di repositori Hono.js (`Incarrier-Be-IDNFEST`).
2. Jalankan `python -m scripts.evaluate_samples` menggunakan provider gratis yang dipilih tim (`ollama`, `groq`, atau `gemini`), lalu catat *evidence precision*, *recall*, dan *quote validity rate*.
3. Perluas `dataset/sample_answers.json` dan `dataset/annotations.json` ke 20–30+ sampel dengan tinjauan *second reviewer* (`second_reviewer_checked: true`).
4. Tambahkan modul **Deterministic Scorer** terpisah (sesuai PRD v3.0 Section 9.1–9.3) setelah rubrik final disetujui tim.
