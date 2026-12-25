# AI Repository Audit — Baseline Snapshot

**Catatan penting:** Ringkasan ini berasal dari snapshot AI service yang diperiksa pada 25 Desember 2026. Pemilik produk menyatakan fitur AI sudah diselesaikan oleh rekan tim. Oleh karena itu, anggap AI service sebagai implementasi fitur yang sudah ada dan perlu dipertahankan; verifikasi ulang source sebelum membuat perubahan.

## Stack yang teramati
FastAPI/Python.

## Endpoint internal yang teridentifikasi pada snapshot
- Coaching Review: `POST /internal/ai/v1/coaching/review`
- Coaching Summary: `POST /internal/ai/v1/coaching/summary`
- Coaching Instructor: `POST /internal/ai/v1/coaching/instructor`
- Tracking analysis: `POST /internal/ai/v1/tracking/analyze`
- Realtime assessment: `POST /internal/ai/v1/assessment/realtime` dan websocket terkait
- Learning path generation: `POST /internal/ai/v1/learning-path/generate`
- Learning path test grading: `POST /internal/ai/v1/learning-path/grade-test`
- Evidence extraction: `POST /internal/v1/evidence-extractions`
- Next question: `POST /internal/v1/interview/next-question`
- Session report: `POST /internal/v1/interview/reports`

Endpoint di atas harus diverifikasi terhadap route/schema aktual; daftar ini bukan pengganti membaca code.

## Area pemeliharaan yang perlu diverifikasi
- Config provider dan production fail-fast behavior.
- Internal API key wajib di production; konfigurasi kosong harus fail closed.
- Pydantic schema strict/versioned dan konsisten dengan BE client schema.
- Output model divalidasi; evidence/provenance dan status insufficient evidence tidak boleh dipalsukan.
- Answer key/token internal tidak bocor ke FE.
- Deterministic fallback diberi status/source yang jelas dan tidak diklaim sebagai hasil generasi model.
- Prompt, rubric, question bank, dan learning assessment tests memiliki versioning/review state yang jelas.

## Batas kerja
- Tidak ada mandat untuk menambah fitur atau rewrite AI service.
- Jika AI service lulus test dan fitur berjalan, jangan ubah hanya untuk merapikan preferensi arsitektur.
- Bug fix/hardening harus punya reproduction, test regresi, dan alasan yang spesifik.
- Jika masalahnya AI endpoint belum dipanggil atau hasil belum disimpan aplikasi, eskalasi ke BE adapter/orchestration/persistence.
- Status audit lama yang menyebut "belum ada adapter BE" adalah temuan lintas repo di BE pada waktu audit, bukan bukti bahwa implementasi AI di dalam repo AI belum selesai.
