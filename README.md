# InCarrier AI Service (`Incarrier-AI-IDNFEST`)

Layanan internal **FastAPI** berbasis Python untuk aplikasi produksi **InCarrier** ([https://inkarier.nusagarudastudio.com/](https://inkarier.nusagarudastudio.com/)). Layanan ini menangani ekstraksi bukti wawancara berbasis kerangka **STAR** (`Situation`, `Task`, `Action`, `Result`), verifikasi kutipan verbatim terhadap transkrip asli, penilaian rubrik deterministik `0–4`, umpan balik tervalidasi, pertanyaan adaptif & laporan sesi untuk backend Hono.js, fitur coaching/tracking/realtime assessment/learning path, serta layanan suara **TTS** (*Text-to-Speech*) dan **STT** (*Speech-to-Text*).

---

## 1. Fitur Utama (Sesuai Implementasi Saat Ini)

- **Ekstraksi Bukti STAR & Verifikasi Kutipan**: Mengekstrak bukti dimensi `Situation`, `Task`, `Action`, dan `Result` dari transkrip jawaban kandidat, memverifikasi kutipan substring + offset karakter terhadap transkrip asli (`quote_validator.py`), serta mengklasifikasikan status dimensi secara deterministik (`status_classifier.py`).
- **Scoring Rubrik Deterministik (`0–4`)**: Menghitung skor terpisah dari LLM menggunakan rubrik berversi `data/rubric_star_v1.json` pada 6 dimensi berbobot (`situation` `0.15`, `task` `0.15`, `action` `0.25`, `result` `0.20`, `relevance` `0.15`, `communication_clarity` `0.10`).
- **Pemilihan Probe & Umpan Balik Rina**: Memilih pertanyaan lanjutan (*probe*) deterministik untuk dimensi STAR yang belum terpenuhi (`probe_selector.py`) dan menghasilkan umpan balik persona Rina yang tervalidasi dengan *fallback* deterministik (`feedback_writer.py`).
- **Kontrak Integrasi Backend Hono.js (`/internal/v1/*`)**: Adapter kontrak ketat (`hono_adapter.py`) untuk ekstraksi bukti, generasi satu pertanyaan wawancara adaptif (mendukung header `Idempotency-Key`), dan pembuatan laporan sesi wawancara.
- **Coaching, Tracking, Realtime Assessment & Learning Path (`/internal/ai/v1/*`)**:
  - **Review (`POST /internal/ai/v1/coaching/review`)**: Review menyeluruh berbasis bukti terverifikasi, verdict, checklist perbaikan, dan provenance data asli.
  - **Summary (`POST /internal/ai/v1/coaching/summary`)**: Ringkasan (`brief`, `detailed`, atau `bullet_points`) untuk satu jawaban maupun multi-turn.
  - **Instructor (`POST /internal/ai/v1/coaching/instructor`)**: Diagnostik kesalahan terstruktur, panduan instruktur, dan template STAR jujur.
  - **Tracking (`POST /internal/ai/v1/tracking/analyze`)**: Analisis tren progres kronologis, level penguasaan per dimensi, kesalahan berulang, dan tingkat kesiapan.
  - **Realtime Assessment (`POST /internal/ai/v1/assessment/realtime` & `WS /internal/ai/v1/assessment/realtime/ws`)**: Evaluasi langsung berbasis transkrip & telemetri (termasuk dukungan streaming WebSocket).
  - **Learning Path & Test Grading (`POST /internal/ai/v1/learning-path/generate` & `POST /internal/ai/v1/learning-path/grade-test`)**: Generator jalur belajar & soal tes adaptif dengan opsi `redact_answer_keys: true` (kunci jawaban disegel dalam `answer_key_token` berbasis HMAC-SHA256) serta penilai jawaban tes.
- **Layanan Suara TTS & STT (`/internal/ai/v1/speech/*`)**:
  - **TTS (`POST /internal/ai/v1/speech/tts`)**: Sintesis teks ke audio MP3 (`audio/mpeg`) menggunakan `edge-tts` (Microsoft Edge Neural TTS) atau `mock`.
  - **STT (`POST /internal/ai/v1/speech/stt`)**: Transkripsi unggahan audio (`multipart/form-data`) ke teks melalui Gemini multimodal audio, Groq Whisper, OpenAI-compatible, atau `mock`, tanpa menyimpan berkas audio.
- **Keamanan Internal Fail-Closed**: Autentikasi via `X-Internal-API-Key` atau `Authorization: Bearer <key>`. Pada lingkungan `production`, `prod`, atau `staging`, layanan menolak permintaan bila `INTERNAL_API_KEY` kosong dan menolak `LLM_PROVIDER=mock`.

---

## 2. Tech Stack

- **Bahasa & Runtime**: Python 3.12 (image `python:3.12-slim` pada `Dockerfile`; mendukung Python 3.11+)
- **Web Framework & Server**: FastAPI (`>=0.115.0`), Uvicorn (`uvicorn[standard]>=0.32.0`)
- **Validasi & Konfigurasi**: Pydantic v2 (`>=2.9.0`), `pydantic-settings` (`>=2.6.0`), `python-dotenv`
- **HTTP Client & Speech**: `httpx` (`>=0.27.0`), `edge-tts` (`>=7.0.0`), `python-multipart` (`>=0.0.12`)
- **Pengujian**: `pytest` (`>=8.3.0`), `pytest-asyncio` (`>=0.24.0`)
- **Container**: Docker (`Dockerfile` dengan non-root user `appuser` dan `HEALTHCHECK` ke `/health`)

---

## 3. Hubungan Arsitektur (`FE ↔ BE ↔ AI`) & Panduan Integrasi

```text
[Frontend Web]  <── HTTPS ──>  [Backend Hono.js]  <── HTTP / WS (Internal API Key) ──>  [AI Service FastAPI]
 (InCarrier FE)               (Incarrier-Be-IDNFEST)                                   (Incarrier-AI-IDNFEST)
```

- **Frontend (FE)**: Berinteraksi hanya dengan Backend (mengirim jawaban teks/audio, menampilkan pertanyaan, skor, umpan balik, coaching, dan learning path). Frontend tidak pernah memegang `INTERNAL_API_KEY` atau `answer_key_token`.
- **Backend Hono.js (BE — `Incarrier-Be-IDNFEST`)**: Mengelola autentikasi pengguna, sesi wawancara, database, penyimpanan `answer_key_token`, serta meneruskan permintaan ke AI Service menggunakan header `Authorization: Bearer <INTERNAL_API_KEY>` atau `X-Internal-API-Key` (serta `X-Request-ID` / `X-Request-Id` untuk pelacakan).
- **AI Service FastAPI (AI — repo ini)**: Layanan *stateless* yang menjalankan pemrosesan LLM/deterministik/speech dan mengembalikan respons terstruktur beserta kode error konsisten (`401`, `413`, `422`, `502`, `503`).

### Catatan Integrasi Backend Hono.js

1. **Autentikasi Internal**: Kirim `Authorization: Bearer <INTERNAL_API_KEY>` atau `X-Internal-API-Key: <INTERNAL_API_KEY>` pada setiap permintaan.
2. **Keamanan Kunci Jawaban Learning Path**: Saat memanggil `POST /internal/ai/v1/learning-path/generate`, kirim `redact_answer_keys: true` dan simpan `answer_key_token` di database backend (jangan dikirim ke browser). Saat pengguna mengirim jawaban, teruskan `items` + `submissions` + `answer_key_token` ke `POST /internal/ai/v1/learning-path/grade-test`.
3. **Tracking Progres**: Kumpulkan riwayat evaluasi sesi/tes pengguna dari database backend lalu kirim ke `POST /internal/ai/v1/tracking/analyze`.
4. **Realtime WebSocket**: Proxy koneksi dari frontend ke `WS /internal/ai/v1/assessment/realtime/ws` melalui backend dengan header `Authorization: Bearer <INTERNAL_API_KEY>` atau `X-Internal-API-Key` (juga mendukung query `?api_key=<key>`).

---

## 4. Struktur Proyek

```text
.
├── app/
│   ├── main.py                      # Entrypoint FastAPI, lifespan HTTP pool, GET /health, error handlers
│   ├── api/
│   │   ├── deps.py                  # Auth internal (X-Internal-API-Key / Bearer), validasi panjang transkrip, error mapping
│   │   └── routes/
│   │       ├── ai_features.py       # /internal/ai/v1/coaching/*, tracking, assessment/realtime (+ WS), learning-path/*
│   │       ├── evidence.py          # POST /internal/ai/v1/evidence/extract
│   │       ├── hono_v1.py           # /internal/v1/evidence-extractions, interview/next-question, interview/reports
│   │       ├── interview.py         # POST /internal/ai/v1/interview/evaluate
│   │       └── speech.py            # POST /internal/ai/v1/speech/tts & /internal/ai/v1/speech/stt
│   ├── core/
│   │   ├── config.py                # Konfigurasi pydantic-settings (.env)
│   │   └── logging.py               # Logging aman tanpa isi transkrip/secret
│   ├── llm/
│   │   ├── base.py                  # Interface LLMClient & hierarki exception LLM
│   │   ├── mock_client.py           # Mock client lokal untuk pengembangan & test
│   │   └── provider_client.py       # Adapter OpenAI-compatible (Ollama, Groq, Gemini, openai_compatible)
│   ├── schemas/
│   │   ├── coaching.py              # Schema Review, Summary, Instructor, dan Tracking
│   │   ├── evidence.py              # Schema ekstraksi bukti STAR, HealthResponse, ErrorResponse
│   │   ├── feedback.py              # Schema umpan balik Rina
│   │   ├── hono_contract.py         # Schema ketat untuk kontrak /internal/v1/* (Hono.js)
│   │   ├── interview.py             # Schema evaluasi jawaban interview end-to-end
│   │   ├── learning_path.py         # Schema Realtime Assessment & Learning Path generate/grade
│   │   ├── question_bank.py         # Schema struktur pertanyaan & probe (ProbeDimension, QuestionItem)
│   │   ├── rubric.py                # Schema rubrik STAR berversi
│   │   ├── scoring.py               # Schema scoring deterministik & ProbeSuggestion
│   │   └── speech.py                # Schema TTSSynthesizeRequest & STTTranscribeResponse
│   └── services/
│       ├── coaching_service.py      # Layanan Review, Summary, Instructor, dan analyze_tracking
│       ├── content_loader.py        # Loader rubrik STAR berversi dari folder data/
│       ├── extractor.py             # Orkestrasi ekstraksi & validasi bukti STAR
│       ├── feedback_writer.py       # Penulis umpan balik Rina + validator + fallback deterministik
│       ├── hono_adapter.py          # Adapter kontrak /internal/v1/* untuk Hono.js
│       ├── interview_evaluator.py   # Orkestrasi evaluasi interview end-to-end
│       ├── json_parser.py           # Parser JSON LLM dengan pembersihan code fence
│       ├── learning_path_service.py # Generator Learning Path & penilai tes (HMAC answer_key_token)
│       ├── probe_selector.py        # Pemilihan probe deterministik
│       ├── prompt_builder.py        # Loader template prompt, normalisasi whitespace, perakitan prompt
│       ├── quote_validator.py       # Verifikasi substring verbatim & char offsets
│       ├── realtime_assessor.py     # Layanan penilaian wawancara realtime berbasis data aktual
│       ├── scorer.py                # Scorer deterministik 0–4 pada 6 dimensi rubrik
│       ├── speech_service.py        # Layanan TTS (edge-tts/mock) & STT (Gemini/Groq/OpenAI-compatible/mock)
│       └── status_classifier.py     # Klasifikasi status dimensi STAR secara deterministik
├── data/
│   └── rubric_star_v1.json          # Rubrik penilaian STAR 0–4 (6 dimensi berbobot)
├── dataset/
│   ├── annotations.json             # Anotasi acuan untuk sample_answers.json
│   ├── benchmark_annotations.json   # Anotasi acuan benchmark Gate G3
│   ├── benchmark_answers.json       # Dataset jawaban benchmark Gate G3
│   └── sample_answers.json          # Contoh jawaban wawancara untuk evaluasi smoke
├── docs/
│   ├── API_CONTRACT.md              # Dokumentasi kontrak API bersama
│   ├── ARCHITECTURE.md              # Dokumentasi arsitektur bersama
│   ├── DECISIONS.md                 # Catatan keputusan arsitektur (ADR)
│   └── PRD.md                       # Product Requirements Document bersama
├── prompts/
│   ├── adaptive_next_question_v1.txt # Prompt generasi pertanyaan wawancara adaptif
│   ├── coaching_assistant_v1.txt    # Prompt review, ringkasan, dan instruktur
│   ├── feedback_writer_v1.txt       # Prompt umpan balik persona Rina
│   ├── learning_path_test_v1.txt    # Prompt generator Learning Path & soal tes
│   ├── session_report_v1.txt        # Prompt laporan ringkasan sesi wawancara
│   ├── star_extraction_v1.txt       # Prompt ekstraksi STAR v1
│   └── star_extraction_v2.txt       # Prompt ekstraksi STAR v2 (default)
├── reports/
│   ├── blind_review_guide.md        # Panduan blind human review
│   ├── blind_review_sheet.csv       # Lembar blind review
│   └── gate_g3_benchmark.json       # Arsip hasil benchmark Gate G3
├── scripts/
│   ├── benchmark_pipeline.py        # Benchmark end-to-end ekstraksi, kesesuaian skor, & latensi (Gate G3)
│   ├── evaluate_samples.py          # Smoke evaluator terhadap sample_answers.json & annotations.json
│   ├── export_blind_review.py       # Ekspor lembar CSV & panduan blind human review
│   ├── score_human_review.py        # Hitung inter-rater agreement dari hasil blind review
│   └── smoke_ai_features.py         # Smoke test fitur coaching, tracking, realtime, & learning path
├── tests/                           # Suite unit & integration test pytest
├── .env.example                     # Contoh variabel environment (tanpa secret)
├── Dockerfile                       # Definisi container produksi
├── requirements.txt                 # Daftar dependensi Python
└── README.md
```

---

## 5. Variabel Environment

Salin `.env.example` menjadi `.env` untuk pengembangan lokal (`.env` sudah masuk `.gitignore` dan tidak boleh di-commit). Seluruh variabel berikut didefinisikan di `app/core/config.py`:

| Variabel | Default di `config.py` | Keterangan |
| --- | --- | --- |
| `APP_ENV` | `development` | Lingkungan runtime (`development`, `production`, `prod`, `staging`) |
| `APP_NAME` | `inkarier-ai` | Nilai `service` yang dikembalikan oleh `GET /health` |
| `LOG_LEVEL` | `INFO` | Level logging aplikasi |
| `LLM_PROVIDER` | `mock` | Provider LLM: `mock`, `gemini`, `groq`, `ollama`, atau `openai_compatible` |
| `LLM_MODEL` | `mock-star-extractor` | Nama model pada provider LLM aktif |
| `LLM_API_KEY` | *(kosong)* | API key provider LLM (wajib untuk `gemini`, `groq`, `openai_compatible`) |
| `LLM_BASE_URL` | *(kosong)* | Override base URL OpenAI-compatible (opsional) |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Timeout HTTP (detik) ke provider LLM (`45` di `.env.example`) |
| `EXTRACTOR_VERSION` | `0.1.0` | Versi service pada metadata & OpenAPI |
| `PROMPT_VERSION` | `star_extraction_v2` | Nama file prompt ekstraksi STAR di `prompts/` |
| `FEEDBACK_PROMPT_VERSION` | `feedback_writer_v1` | Nama file prompt umpan balik Rina di `prompts/` |
| `ADAPTIVE_PROMPT_VERSION` | `adaptive_next_question_v1` | Nama file prompt pertanyaan adaptif di `prompts/` |
| `REPORT_PROMPT_VERSION` | `session_report_v1` | Nama file prompt laporan sesi di `prompts/` |
| `COACHING_PROMPT_VERSION` | `coaching_assistant_v1` | Nama file prompt coaching di `prompts/` |
| `LEARNING_PATH_PROMPT_VERSION` | `learning_path_test_v1` | Nama file prompt Learning Path & tes di `prompts/` |
| `RUBRIC_VERSION` | `rubric_star_v1` | Nama file rubrik JSON berversi di `data/` |
| `MAX_TRANSCRIPT_CHARS` | `12000` | Batas maksimum panjang karakter transkrip |
| `INTERNAL_API_KEY` | *(kosong)* | Kunci autentikasi internal (`X-Internal-API-Key` / `Authorization: Bearer`). Wajib di `production`/`prod`/`staging` |
| `TTS_PROVIDER` | `edge` | Provider TTS: `edge` (`edge-tts`) atau `mock` |
| `TTS_VOICE_ID` | `id-ID-GadisNeural` | Default voice TTS bahasa Indonesia |
| `TTS_VOICE_EN` | `en-US-JennyNeural` | Default voice TTS bahasa Inggris |
| `TTS_MAX_CHARS` | `1500` | Batas maksimum panjang karakter teks untuk sintesis TTS |
| `TTS_TIMEOUT_SECONDS` | `20.0` | Timeout (detik) proses sintesis TTS |
| `STT_PROVIDER` | `gemini` | Provider STT: `gemini`, `groq`, `openai_compatible`, atau `mock` |
| `STT_MODEL` | `gemini-3.1-flash-lite` | Model STT yang digunakan |
| `STT_API_KEY` | *(kosong)* | API key STT; jika kosong dan `STT_PROVIDER == LLM_PROVIDER`, otomatis menggunakan `LLM_API_KEY` |
| `STT_BASE_URL` | *(kosong)* | Override base URL STT (opsional) |
| `STT_MAX_AUDIO_BYTES` | `10485760` | Batas ukuran maksimum file audio STT dalam byte (10 MB) |
| `STT_TIMEOUT_SECONDS` | `30.0` | Timeout HTTP (detik) untuk permintaan STT |

### Contoh Pengaturan Provider LLM

- **Pengembangan/test lokal tanpa internet (`mock`)**: `LLM_PROVIDER=mock`, `LLM_MODEL=mock-star-extractor`
- **Ollama lokal**: `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen2.5:3b`, `LLM_BASE_URL=http://localhost:11434/v1`
- **Groq**: `LLM_PROVIDER=groq`, `LLM_MODEL=llama-3.1-8b-instant`, isi `LLM_API_KEY`
- **Gemini (OpenAI-compatible endpoint)**: `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, isi `LLM_API_KEY`

---

## 6. Daftar Endpoint API

Seluruh endpoint di bawah diambil langsung dari `app/main.py` dan `app/api/routes/`. Kecuali `GET /health`, seluruh endpoint dilindungi oleh `INTERNAL_API_KEY` (via `X-Internal-API-Key` atau `Authorization: Bearer <key>`, dan khusus WebSocket juga mendukung query `?api_key=<key>`).

### Health Check (`app/main.py`)
- `GET /health` — Mengembalikan `{"status": "ok", "service": "<APP_NAME>"}`.

### Kontrak Backend Hono.js (`app/api/routes/hono_v1.py`)
- `POST /internal/v1/evidence-extractions` — Ekstraksi bukti & scoring STAR sesuai kontrak ketat Hono.js (`HonoEvidenceExtractionRequest` → `HonoEvidenceExtractionResponse`).
- `POST /internal/v1/interview/next-question` — Generasi satu pertanyaan wawancara adaptif (mendukung header `Idempotency-Key`).
- `POST /internal/v1/interview/reports` — Generasi laporan ringkasan sesi wawancara.

### Ekstraksi Bukti & Evaluasi Interview (`app/api/routes/evidence.py`, `app/api/routes/interview.py`)
- `POST /internal/ai/v1/evidence/extract` — Ekstraksi dan verifikasi kutipan bukti STAR dari transkrip.
- `POST /internal/ai/v1/interview/evaluate` — Orkestrasi evaluasi lengkap satu giliran wawancara (ekstraksi, scoring `0–4`, probe selector, dan umpan balik Rina).

### Coaching, Tracking, Realtime Assessment & Learning Path (`app/api/routes/ai_features.py`)
- `POST /internal/ai/v1/coaching/review` — Review terstruktur berbasis bukti terverifikasi.
- `POST /internal/ai/v1/coaching/summary` — Ringkasan jawaban/sesi (`brief`, `detailed`, atau `bullet_points`).
- `POST /internal/ai/v1/coaching/instructor` — Diagnostik kesalahan jawaban, panduan instruktur, dan template STAR jujur.
- `POST /internal/ai/v1/tracking/analyze` — Analisis progres kronologis, level penguasaan, dan kesalahan berulang.
- `POST /internal/ai/v1/assessment/realtime` — Penilaian wawancara realtime berbasis transkrip & telemetri.
- `WS /internal/ai/v1/assessment/realtime/ws` — Streaming penilaian wawancara realtime melalui WebSocket.
- `POST /internal/ai/v1/learning-path/generate` — Generator Learning Path & soal tes adaptif (mendukung `redact_answer_keys: true` + `answer_key_token`).
- `POST /internal/ai/v1/learning-path/grade-test` — Penilai jawaban tes Learning Path (menggunakan `answer_key_token` otoritatif bila dikirim).

### Layanan Speech TTS & STT (`app/api/routes/speech.py`)
- `POST /internal/ai/v1/speech/tts` — Sintesis teks ke audio `audio/mpeg` (MP3).
  - **Body JSON**:
    ```json
    {
      "text": "Halo, silakan perkenalkan diri Anda secara singkat.",
      "language": "id-ID",
      "rate": 1.0,
      "voice": null
    }
    ```
  - **Respons (`200 OK`)**: biner MP3 (`Content-Type: audio/mpeg`) dengan header `Cache-Control: no-store`, `X-TTS-Provider`, dan `X-TTS-Voice`.
- `POST /internal/ai/v1/speech/stt` — Transkripsi audio ke teks (`multipart/form-data`).
  - **Form fields**: `file` (audio: `webm`, `ogg`, `mp3`, `m4a`/`mp4`, `wav`, `flac`; maks. `STT_MAX_AUDIO_BYTES`), `language` (opsional, default `"id-ID"`).
  - **Respons (`200 OK`)**:
    ```json
    {
      "transcript": "Saya memimpin proyek aplikasi kampus selama tiga bulan.",
      "language": "id",
      "provider": "gemini",
      "model": "gemini-3.1-flash-lite",
      "duration_seconds": null,
      "confidence": null
    }
    ```

### Format Error Konsisten

Seluruh error terkontrol dikembalikan dalam bentuk:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "request_id": "req-001"
  }
}
```

Kode status umum:
- `401` — `UNAUTHORIZED`
- `413` — `PAYLOAD_TOO_LARGE` (ukuran file audio STT melebihi batas)
- `422` — `VALIDATION_ERROR`
- `502` — `LLM_MALFORMED_OUTPUT`, `LLM_PROVIDER_ERROR`, `TTS_PROVIDER_ERROR`, `STT_PROVIDER_ERROR`
- `503` — `LLM_TIMEOUT`, `LLM_RATE_LIMIT`, `TTS_TIMEOUT`, `STT_NOT_CONFIGURED`, `STT_TIMEOUT`, `STT_RATE_LIMIT`

---

## 7. Instalasi & Cara Menjalankan

### Lokal (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Lokal (Linux / macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Dokumentasi Swagger UI tersedia di `http://localhost:8000/docs` saat server berjalan.

### Docker

```bash
docker build -t incarrier-ai .
docker run --rm -p 8000:8000 --env-file .env incarrier-ai
```

---

## 8. Pengujian & Script Evaluasi

### Menjalankan Test Suite (Mode Mock)

**Windows PowerShell:**
```powershell
$env:LLM_PROVIDER='mock'; python -m pytest -q
```

**Linux / macOS:**
```bash
LLM_PROVIDER=mock python -m pytest -q
```

### Script Evaluasi & Benchmark (`scripts/`)

```bash
python -m scripts.evaluate_samples      # Smoke evaluation terhadap dataset/sample_answers.json
python -m scripts.smoke_ai_features     # Smoke test fitur coaching, tracking, realtime, & learning path
python -m scripts.benchmark_pipeline    # Benchmark end-to-end Gate G3
python -m scripts.export_blind_review   # Ekspor lembar blind human review
python -m scripts.score_human_review    # Hitung inter-rater agreement hasil blind review
```

---

## 9. Dokumentasi Bersama (`docs/`)

Repository ini menyimpan salinan dokumen bersama lintas tim di folder `docs/`:
- `docs/PRD.md` — Product Requirements Document
- `docs/ARCHITECTURE.md` — Desain arsitektur sistem
- `docs/API_CONTRACT.md` — Kontrak API lintas layanan
- `docs/DECISIONS.md` — Architecture Decision Records (ADR)
