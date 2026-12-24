# INKARIER — STAR Evidence Extractor & Interview Evaluator

Internal Python **FastAPI** AI service untuk mengekstrak bukti wawancara berbasis kerangka **STAR** (`Situation`, `Task`, `Action`, `Result`) dari transkrip jawaban kandidat, memverifikasi kutipan terhadap transkrip asli, menghitung skor rubrik `0–4` secara deterministik, memilih *curated probe*, dan menghasilkan umpan balik Rina yang tervalidasi.

> **Batas tanggung jawab:** Service ini menangani ekstraksi bukti, scoring deterministik rubrik `0–4`, pemilihan probe terkurasi, dan penulisan feedback. Penyimpanan database, autentikasi user, dan orkestrasi sesi tetap menjadi tanggung jawab backend utama (Hono.js).

---

## 1. Struktur Proyek

```text
.
├── app/
│   ├── main.py                      # Entrypoint FastAPI, /health, error handlers
│   ├── api/
│   │   ├── deps.py                  # Shared auth (Bearer / X-Internal-API-Key), validation, error mapping
│   │   └── routes/
│   │       ├── evidence.py          # POST /internal/ai/v1/evidence/extract
│   │       ├── interview.py         # POST /internal/ai/v1/interview/evaluate
│   │       └── hono_v1.py           # /internal/v1/* kontrak strict untuk Incarier-Be-IDNFEST (Hono.js)
│   ├── core/
│   │   ├── config.py                # Konfigurasi pydantic-settings (.env)
│   │   └── logging.py               # Logging aman (tanpa isi transkrip/secret)
│   ├── schemas/                     # Request, response, rubric, question bank, scoring, feedback
│   ├── services/
│   │   ├── content_loader.py        # Loader rubrik & bank soal berversi
│   │   ├── prompt_builder.py        # Normalisasi whitespace & perakitan prompt
│   │   ├── json_parser.py           # Shared JSON fence-stripping + Pydantic parser
│   │   ├── extractor.py             # Orkestrasi ekstraksi & validasi bukti STAR
│   │   ├── quote_validator.py       # Verifikasi substring verbatim & char offsets
│   │   ├── status_classifier.py     # Klasifikasi deterministik dimensi STAR
│   │   ├── scorer.py                # Scoring deterministik 0-4 (6 dimensi PRD)
│   │   ├── probe_selector.py        # Pemilihan probe terkurasi dari bank soal
│   │   ├── feedback_writer.py       # Feedback Rina + output validator + fallback
│   │   ├── hono_adapter.py          # Adapter strict Zod contract untuk Hono.js (/internal/v1/*)
│   │   └── interview_evaluator.py   # Orkestrasi end-to-end satu giliran interview
│   └── llm/
│       ├── base.py                  # Interface LLMClient & exception hierarchy
│       ├── mock_client.py           # Mock client lokal tanpa biaya API
│       └── provider_client.py       # Adapter OpenAI-compatible (Ollama/Groq/Gemini)
├── data/
│   ├── rubric_star_v1.json          # Rubrik 0-4 berversi (6 dimensi PRD v3.0)
│   └── question_bank_v1.json        # Bank soal terkurasi + probes S/T/A/R
├── prompts/
│   ├── star_extraction_v1.txt       # Prompt STAR v1
│   ├── star_extraction_v2.txt       # Prompt STAR v2 (mendukung is_partial & batas ketat)
│   ├── feedback_writer_v1.txt       # Prompt persona Rina untuk umpan balik grounded
│   ├── adaptive_next_question_v1.txt # Prompt generasi 1 pertanyaan adaptif Rina
│   └── session_report_v1.txt        # Prompt ringkasan laporan sesi wawancara
├── dataset/
│   ├── sample_answers.json          # 12 contoh jawaban interview beragam
│   └── annotations.json             # Skema dan anotasi acuan manusia
├── scripts/
│   └── evaluate_samples.py          # Smoke evaluator (quote validity & status agreement)
├── tests/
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
| `PROMPT_VERSION` | `star_extraction_v2` | Nama file prompt ekstraksi di folder `prompts/` |
| `FEEDBACK_PROMPT_VERSION` | `feedback_writer_v1` | Nama file prompt feedback Rina di folder `prompts/` |
| `ADAPTIVE_PROMPT_VERSION` | `adaptive_next_question_v1` | Prompt pertanyaan adaptif untuk `/internal/v1/interview/next-question` |
| `REPORT_PROMPT_VERSION` | `session_report_v1` | Prompt laporan sesi untuk `/internal/v1/interview/reports` |
| `COACHING_PROMPT_VERSION` | `coaching_assistant_v1` | Prompt review, ringkasan, dan instruktur pada `/internal/ai/v1/coaching/*` |
| `LEARNING_PATH_PROMPT_VERSION` | `learning_path_test_v1` | Prompt generator Learning Path & tes pada `/internal/ai/v1/learning-path/generate` |
| `RUBRIC_VERSION` | `rubric_star_v1` | File rubrik `0–4` di folder `data/` |
| `QUESTION_BANK_VERSION` | `question_bank_v1` | File bank soal & probe terkurasi di folder `data/` |
| `MAX_TRANSCRIPT_CHARS` | `12000` | Batas panjang maksimal karakter transkrip |
| `INTERNAL_API_KEY` | *(kosong)* | Opsional; jika diisi, wajib dikirim via `Authorization: Bearer <key>` atau `X-Internal-API-Key` |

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
    "prompt_version": "star_extraction_v2",
    "extractor_version": "0.1.0"
  }
}
```

### `POST /internal/ai/v1/interview/evaluate`

Endpoint lengkap untuk Hono.js: menjalankan ekstraksi bukti, verifikasi kutipan, scoring deterministik (`0–4` pada 6 dimensi PRD), pemilihan probe terkurasi, serta feedback Rina yang tervalidasi (dengan fallback deterministik otomatis bila LLM feedback bermasalah).

**Contoh Request:**

```json
{
  "request_id": "eval-001",
  "turn_id": "turn-1",
  "question_id": "q-conflict-01",
  "language": "id",
  "source_modality": "voice",
  "transcript_edited": true,
  "transcript": "Pada proyek akhir semester 6, tim saya mengalami konflik karena dua anggota tidak sepakat soal pembagian modul...",
  "options": {
    "include_summary": true,
    "include_feedback": true
  }
}
```

**Contoh Pemanggilan dari Backend Hono.js:**

```ts
const controller = new AbortController();
const timeout = setTimeout(() => controller.abort(), 35_000);

try {
  const res = await fetch(`${process.env.AI_SERVICE_URL}/internal/ai/v1/interview/evaluate`, {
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
      turn_id: turnId,
      question_id: questionId,
      language: "id",
      source_modality: sourceModality,
      transcript_edited: transcriptEdited,
      transcript,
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

**Status HTTP Error Konsisten:**
- `401` (`UNAUTHORIZED`): header `X-Internal-API-Key` tidak valid/hilang saat `INTERNAL_API_KEY` aktif.
- `422` (`VALIDATION_ERROR`): field wajib kosong, `question_id` tidak ditemukan saat `question` kosong, atau panjang transkrip melebihi `MAX_TRANSCRIPT_CHARS`.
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

### Fitur Coaching, Tracking, Realtime Assessment, & Learning Path (`/internal/ai/v1/*`)

Seluruh endpoint berikut memakai autentikasi yang sama (`X-Internal-API-Key` atau `Authorization: Bearer <INTERNAL_API_KEY>`) dan mengembalikan format error konsisten (`401`, `422`, `502`, `503`):

- `POST /internal/ai/v1/coaching/review` — Review menyeluruh berbasis bukti terverifikasi, verdict (`READY` / `NEEDS_IMPROVEMENT` / `INSUFFICIENT_EVIDENCE`), checklist perbaikan, dan provenance data asli.
- `POST /internal/ai/v1/coaching/summary` — Ringkasan (`brief`, `detailed`, atau `bullet_points`) dari satu jawaban maupun multi-turn.
- `POST /internal/ai/v1/coaching/instructor` — Diagnostik kesalahan terstruktur (`TEAM_ONLY_CONTRIBUTION`, `MISSING_STAR_DIMENSION`, `VAGUE_OR_UNMEASURED_RESULT`, `OFF_TOPIC_OR_LOW_RELEVANCE`, `TOO_SHORT_OR_INCOMPLETE`, `WEAK_STRUCTURE_CLARITY`, `EXCESSIVE_FILLER_WORDS`), panduan instruktur, dan template STAR jujur.
- `POST /internal/ai/v1/tracking/analyze` — Analisis tren progres lintas waktu, `mastery_level` per dimensi, kesalahan berulang (`persistent` / `occasional` / `improving`), dan `readiness_level`.
- `POST /internal/ai/v1/assessment/realtime` — Penilaian langsung berbasis data asli & telemetri (WPM, pacing, filler words, cakupan STAR, status `STREAMING_PARTIAL` saat `is_final=false`, serta snapshot kumulatif sesi).
- `WS /internal/ai/v1/assessment/realtime/ws` — Versi WebSocket streaming untuk penilaian realtime (auth via header `X-Internal-API-Key`, `Authorization: Bearer <key>`, atau query `?api_key=<key>`).
- `POST /internal/ai/v1/learning-path/generate` — Generator Learning Path & soal tes adaptif (`multiple_choice`, `error_spotting`, `star_scenario`). Set `redact_answer_keys: true` agar `correct_option_id` dihapus dari payload respons dan dikirim tersegel dalam `answer_key_token` (HMAC-SHA256).
- `POST /internal/ai/v1/learning-path/grade-test` — Penilai tes Learning Path berbasis jawaban asli kandidat (menggunakan `answer_key_token` sebagai sumber kunci jawaban otoritatif saat dikirim).

**Panduan Integrasi Backend Hono.js (`Incarrier-Be-IDNFEST`):**
1. **Keamanan Kunci Jawaban Learning Path:** Saat memanggil `/learning-path/generate`, selalu kirim `redact_answer_keys: true`. Simpan `answer_key_token` di database backend (jangan pernah dikirim ke browser). Saat user submit jawaban, kirim kembali `items` + `submissions` + `answer_key_token` dari server ke `/learning-path/grade-test`.
2. **Tracking Progres:** Kumpulkan riwayat evaluasi sesi/tes user dari database backend lalu kirim ke `POST /internal/ai/v1/tracking/analyze`.
3. **Realtime WebSocket:** Proxy koneksi dari frontend ke `WS /internal/ai/v1/assessment/realtime/ws` melalui backend Hono.js (dengan header `Authorization: Bearer <AI_SERVICE_API_KEY>`).

**Smoke Test Provider Aktif (Live LLM atau Mock):**
```bash
python -m scripts.smoke_ai_features
```

---

## 6. Deployment (Docker & Cloud)

Service ini sudah dilengkapi `Dockerfile` dan `.dockerignore` yang membaca `PORT` (default `8000`) serta menyertakan `HEALTHCHECK` ke `GET /health`.

### Build & Run dengan Docker

```bash
docker build -t inkarier-ai:latest .
docker run -d --name inkarier-ai \
  -p 8000:8000 \
  --env-file .env \
  -e APP_ENV=production \
  inkarier-ai:latest
```

### Variabel Wajib Saat Deploy ke Cloud

Pastikan variabel berikut diset di dashboard platform deploy (jangan commit `.env`):
- `APP_ENV=production`
- `LLM_PROVIDER=gemini` *(atau `groq` / `openai_compatible`)*
- `LLM_MODEL=gemini-3.1-flash-lite`
- `LLM_API_KEY=<api-key-provider>`
- `INTERNAL_API_KEY=<secret-acak-minimal-32-karakter>` *(samakan dengan `AI_SERVICE_API_KEY` di backend Hono.js)*
- `PROMPT_VERSION=star_extraction_v2`
- `FEEDBACK_PROMPT_VERSION=feedback_writer_v1`
- `ADAPTIVE_PROMPT_VERSION=adaptive_next_question_v1`
- `REPORT_PROMPT_VERSION=session_report_v1`
- `RUBRIC_VERSION=rubric_star_v1`
- `QUESTION_BANK_VERSION=question_bank_v1`

Setelah container live, isi `AI_SERVICE_BASE_URL=https://<domain-service-ai-anda>` dan `AI_SERVICE_API_KEY=<INTERNAL_API_KEY>` pada environment backend Hono.js (`Incarrier-Be-IDNFEST`).