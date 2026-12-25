# AGENTS.md — INKARIER AI Service

Instruksi untuk AI coding agent yang bekerja di repository AI service INKARIER.

## Status dan batas scope
AI service dianggap **sudah selesai secara fitur menurut keputusan owner saat dokumen ini dibuat**. Perlakukan implementasi yang ada sebagai baseline yang harus dipertahankan. Task default adalah audit, test, perbaikan bug yang terbukti, hardening, dan menjaga kontrak—**bukan rewrite atau membangun ulang AI service**.

Kebutuhan integrasi dari BE bukan alasan untuk menulis ulang fitur AI. Jika BE belum memanggil endpoint yang sudah tersedia, pekerjaan integrasi utamanya berada di repository BE.

## Baca sebelum mengubah kode
1. `docs/PRD.md` dan `docs/PRODUCT_SPEC.md` untuk tujuan produk.
2. `docs/ARCHITECTURE.md` dan `docs/API_CONTRACT.md` untuk batas service dan kontrak.
3. `docs/AI_SERVICE_MAINTENANCE.md` dan `docs/AI_REPO_AUDIT.md` untuk aturan pemeliharaan dan baseline temuan.
4. `docs/SKILLS.md` untuk playbook pengujian dan integrasi.

## Aturan wajib
- AI service adalah internal service untuk analisis/generasi; bukan pemilik login, user session, role, authorization, atau database utama aplikasi.
- Jangan rewrite, mengganti framework/provider, atau mengubah struktur besar tanpa bug/requirement spesifik dan persetujuan owner.
- Pertahankan endpoint, schema Pydantic, enum, prompt, rubric, question bank, dan behavior yang sudah digunakan. Perubahan kontrak harus disepakati dengan BE dan diuji lintas service.
- Validasi output model: struktur, rentang, enum, bukti/provenance, dan semantik score. Jangan mengarang bukti atau metrik.
- Bedakan insufficient evidence dari jawaban salah.
- Realtime assessment tetap provisional; final score-of-record ditentukan oleh flow canonical yang disepakati dengan BE.
- Learning Path harus didasarkan pada diagnosis/bukti nyata. Jangan membuat user history atau progress palsu.
- Pertahankan tipe tes yang ada: `multiple_choice`, `error_spotting`, `star_scenario`, kecuali owner menyetujui tipe baru beserta grader.
- Jangan mengirim answer key, token internal, atau secret ke browser.

## Cara bekerja
1. Reproduksi bug dan temukan endpoint/schema/test yang relevan sebelum mengubah implementasi.
2. Utamakan perubahan minimal, backward compatibility, deterministic tests, dan regresi contract tests.
3. Pisahkan hasil test deterministic dari test yang bergantung provider eksternal.
4. Laporkan apakah perubahan benar-benar diperlukan di AI service atau seharusnya dilakukan di BE.
