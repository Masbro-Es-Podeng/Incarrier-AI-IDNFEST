# INKARIER --- STAR Evidence Extractor

## Implementation Plan & Technical Specification untuk Antigravity AI Agent

**Status:** MVP implementation blueprint\
**Bahasa:** Dokumentasi dan instruksi utama dalam Bahasa Indonesia\
**Peran:** Developer 2 --- AI/ML Engineer\
**Tujuan:** Membangun service Python yang menerima jawaban interview
(teks transkrip), mengekstrak bukti yang relevan terhadap kerangka STAR,
memvalidasi bukti, dan menghasilkan output JSON terstruktur untuk
dievaluasi oleh backend utama INKARIER.

------------------------------------------------------------------------

## 1. Ringkasan proyek

STAR Evidence Extractor adalah komponen AI yang mengubah jawaban
interview kandidat menjadi kumpulan bukti terstruktur berdasarkan:

-   **Situation** --- konteks atau kondisi yang dihadapi.
-   **Task** --- tanggung jawab atau target kandidat.
-   **Action** --- tindakan spesifik yang dilakukan kandidat.
-   **Result** --- hasil, dampak, atau pembelajaran dari tindakan
    tersebut.

Extractor **tidak bertugas menentukan skor akhir kandidat**. Tugasnya
adalah menemukan bukti dari transkrip, mengelompokkan bukti ke dimensi
STAR, menunjukkan kutipan sumber, dan menandai bagian yang belum
didukung bukti. Skor akhir nantinya dihitung oleh modul scoring terpisah
berdasarkan rubrik yang disepakati tim.

### Input

-   ID sesi dan jawaban (opsional untuk prototipe lokal).
-   Pertanyaan interview.
-   Transkrip jawaban kandidat dalam bentuk teks.
-   Bahasa transkrip, jika diketahui.

### Output

-   Ringkasan jawaban.
-   Bukti untuk Situation, Task, Action, Result.
-   Kutipan asli dari transkrip untuk setiap bukti.
-   Posisi kutipan dalam transkrip (jika dapat ditentukan).
-   Status kecukupan bukti per dimensi.
-   Catatan ketidakpastian dan validasi.

### Prinsip wajib

1.  **Evidence-first:** setiap temuan harus didukung kutipan yang
    benar-benar ada di transkrip.
2.  **No invention:** jangan mengarang angka, dampak, peran, hasil, atau
    konteks.
3.  **No forced completion:** jika jawaban tidak menyebutkan Result,
    keluarkan status `INSUFFICIENT_EVIDENCE`, bukan mengisi sendiri.
4.  **Separate extraction from scoring:** jangan menghasilkan skor akhir
    pada tahap extractor.
5.  **Traceability:** simpan kutipan sumber agar hasil AI dapat
    diperiksa manusia.
6.  **Human review:** hasil extractor adalah rekomendasi mesin, bukan
    kebenaran final.

------------------------------------------------------------------------

## 2. Ruang lingkup MVP

### Termasuk

-   Menerima satu transkrip jawaban interview.
-   Preprocessing teks ringan.
-   Ekstraksi bukti STAR menggunakan LLM yang mendukung output JSON
    terstruktur.
-   Validasi bahwa kutipan bukti terdapat di transkrip.
-   Status kecukupan bukti per dimensi.
-   API internal menggunakan FastAPI.
-   Unit test dan contoh dataset kecil.
-   Dokumentasi cara menjalankan service.

### Tidak termasuk pada MVP

-   Training model dari nol.
-   Fine-tuning LLM.
-   Speech-to-text/audio processing.
-   Penentuan skor akhir kandidat.
-   Ranking kandidat.
-   Analisis emosi, ekspresi wajah, atau kepribadian.
-   Penyimpanan langsung ke database utama.
-   Dashboard frontend.

**Catatan integrasi:** pada arsitektur INKARIER, Node.js/Express tetap
menjadi backend utama dan pemilik alur interview serta data aplikasi.
Python/FastAPI menjadi AI service. Untuk MVP, Node.js mengirim transkrip
ke Python melalui REST API dan menerima hasil JSON. Python tidak perlu
menulis langsung ke PostgreSQL.

------------------------------------------------------------------------

## 3. Alur sistem

``` text
Node.js / Express
       |
       | POST /internal/ai/v1/evidence/extract
       v
Python / FastAPI
       |
       v
Input validation (Pydantic)
       |
       v
Text preprocessing
       |
       v
LLM STAR evidence extraction
       |
       v
JSON schema validation
       |
       v
Evidence quote validation
       |
       v
Evidence status classification
       |
       v
Structured JSON response
       |
       v
Node.js stores result / requests scoring
```

### Urutan proses internal

1.  Validasi field wajib dan panjang transkrip.
2.  Normalisasi whitespace tanpa mengubah makna atau menghapus isi.
3.  Kirim pertanyaan dan transkrip ke model dengan instruksi ekstraksi
    ketat.
4.  Parse hasil menjadi schema Pydantic.
5.  Periksa apakah setiap `quote` benar-benar ditemukan dalam transkrip.
6.  Tandai bukti yang gagal diverifikasi.
7.  Tentukan status setiap dimensi berdasarkan bukti yang lolos
    validasi.
8.  Kembalikan JSON dan metadata model/prompt version.

------------------------------------------------------------------------

## 4. Tech stack yang direkomendasikan

Pilih stack sederhana agar mudah dipahami dan diintegrasikan oleh tim
kecil.

  -----------------------------------------------------------------------
  Area                    Pilihan MVP             Kegunaan
  ----------------------- ----------------------- -----------------------
  Bahasa                  Python 3.11 atau 3.12   Bahasa utama AI service

  API                     FastAPI                 Endpoint REST internal

  Schema & validation     Pydantic v2             Validasi input/output
                                                  JSON

  Server lokal            Uvicorn                 Menjalankan FastAPI

  LLM                     Model pretrained        Ekstraksi semantik STAR
                          melalui provider API    
                          atau model lokal yang   
                          kompatibel              

  LLM output              JSON Schema /           Mengurangi output tidak
                          structured output bila  terstruktur
                          tersedia                

  Testing                 pytest                  Unit dan integration
                                                  test

  HTTP client             httpx                   Test API dan
                                                  pemanggilan service
                                                  eksternal

  Config                  pydantic-settings +     Konfigurasi model dan
                          `.env`                  API key

  Logging                 Python logging          Debugging dan audit

  Version control         Git                     Riwayat perubahan

  Container (opsional     Docker                  Menyamakan environment
  MVP)                                            
  -----------------------------------------------------------------------

### Catatan pemilihan model

-   Gunakan **LLM pretrained**, bukan melatih model dari nol.
-   Untuk MVP, prioritaskan model yang mampu memahami Bahasa Indonesia
    dan menghasilkan JSON konsisten.
-   Jika menggunakan provider API, simpan API key hanya di environment
    variable; jangan commit `.env`.
-   Jika menggunakan model lokal, ukur kebutuhan RAM/VRAM dan latency
    terlebih dahulu.
-   RX 580 bukan target akselerasi yang perlu diasumsikan kompatibel
    dengan stack ROCm modern. Mulai dari CPU atau gunakan cloud GPU jika
    eksperimen model lokal membutuhkan akselerator.
-   Jangan mengunci implementasi ke satu vendor. Buat interface
    `LLMClient` agar provider dapat diganti.

### Library minimum

Contoh `requirements.txt` awal:

``` text
fastapi
uvicorn[standard]
pydantic>=2
pydantic-settings
httpx
pytest
pytest-asyncio
python-dotenv
```

Tambahkan SDK provider LLM yang benar-benar dipilih tim. Jangan memasang
banyak framework agent/orchestration sebelum dibutuhkan.

------------------------------------------------------------------------

## 5. Struktur folder proyek

``` text
inkarier-ai/
├── app/
│   ├── main.py
│   ├── api/
│   │   └── routes/
│   │       └── evidence.py
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   ├── schemas/
│   │   └── evidence.py
│   ├── services/
│   │   ├── extractor.py
│   │   ├── prompt_builder.py
│   │   ├── quote_validator.py
│   │   └── status_classifier.py
│   └── llm/
│       ├── base.py
│       └── provider_client.py
├── prompts/
│   └── star_extraction_v1.txt
├── dataset/
│   ├── sample_answers.json
│   └── annotations.json
├── tests/
│   ├── test_schemas.py
│   ├── test_quote_validator.py
│   ├── test_status_classifier.py
│   ├── test_extractor.py
│   └── test_api.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Jangan membuat semua logic di `main.py`. Pisahkan route, schema, prompt,
pemanggilan model, dan validasi agar mudah dites.

------------------------------------------------------------------------

## 6. Kontrak data

### 6.1 Request schema

Endpoint menerima format seperti berikut:

``` json
{
  "request_id": "req-001",
  "question_id": "q-001",
  "question": "Ceritakan pengalaman ketika Anda menyelesaikan konflik dalam tim.",
  "language": "id",
  "transcript": "Pada proyek kuliah, tim saya mengalami ...",
  "options": {
    "include_summary": true
  }
}
```

`request_id` dan `question_id` dapat dibuat opsional pada prototipe
lokal, tetapi sebaiknya tersedia saat integrasi backend.

### 6.2 Response schema yang ditargetkan

``` json
{
  "request_id": "req-001",
  "status": "completed",
  "summary": "Kandidat menjelaskan konflik pembagian tugas dan langkah koordinasi yang dilakukan.",
  "dimensions": {
    "situation": {
      "status": "SUPPORTED",
      "evidence": [
        {
          "text": "Tim saya mengalami konflik karena pembagian tugas tidak jelas.",
          "quote": "tim saya mengalami konflik karena pembagian tugas tidak jelas",
          "source_start": null,
          "source_end": null,
          "confidence": 0.88
        }
      ],
      "missing_information": []
    },
    "task": {
      "status": "SUPPORTED",
      "evidence": [],
      "missing_information": []
    },
    "action": {
      "status": "SUPPORTED",
      "evidence": [],
      "missing_information": []
    },
    "result": {
      "status": "INSUFFICIENT_EVIDENCE",
      "evidence": [],
      "missing_information": [
        "Dampak atau hasil setelah tindakan belum dijelaskan secara eksplisit."
      ]
    }
  },
  "validation": {
    "all_quotes_verified": true,
    "warnings": []
  },
  "metadata": {
    "model": "provider/model-name",
    "prompt_version": "star_extraction_v1",
    "extractor_version": "0.1.0"
  }
}
```

Contoh di atas adalah **kontrak target**, bukan klaim bahwa model sudah
menghasilkan nilai tersebut. Jangan mengisi `confidence` jika
provider/model tidak memberikan nilai yang dapat dipertanggungjawabkan.
Alternatif yang lebih aman untuk MVP adalah menghapus field confidence
dan menggunakan status validasi deterministik.

### 6.3 Definisi status

Gunakan status terbatas berikut:

-   `SUPPORTED`: terdapat minimal satu bukti relevan yang kutipannya
    lolos validasi.
-   `PARTIAL`: ada petunjuk relevan, tetapi bukti belum cukup spesifik
    atau masih ambigu.
-   `INSUFFICIENT_EVIDENCE`: tidak ada bukti eksplisit yang cukup.
-   `INVALID`: output atau kutipan gagal validasi teknis; jangan
    perlakukan sebagai bukti.

Jangan menyamakan `INSUFFICIENT_EVIDENCE` dengan nilai skor nol. Status
ini berarti transkrip tidak menyediakan informasi yang cukup.

------------------------------------------------------------------------

## 7. Tahapan implementasi

### Tahap 0 --- Persiapan dan keputusan teknis

**Tujuan:** memastikan scope dan kontrak disepakati sebelum coding.

Pekerjaan: 1. Buat repository `inkarier-ai`. 2. Pastikan versi Python
dan cara menjalankan proyek. 3. Tentukan apakah LLM dipanggil melalui
API provider atau model lokal. 4. Tentukan model yang memahami Bahasa
Indonesia. 5. Sepakati kontrak request/response dengan Developer
Backend. 6. Simpan prompt dengan versioning.

Output: - Repository siap. - `README.md`. - `requirements.txt`. -
`.env.example`. - Draft request/response JSON.

Kriteria selesai: - Service dapat dibuat dan dijalankan secara lokal. -
Tim backend memahami kontrak endpoint.

### Tahap 1 --- Bangun kerangka FastAPI

**Tujuan:** membuat service berjalan tanpa AI terlebih dahulu.

Pekerjaan: 1. Buat struktur folder. 2. Buat `app/main.py`. 3. Buat
endpoint `GET /health`. 4. Buat schema request dan response menggunakan
Pydantic. 5. Buat endpoint sementara yang mengembalikan response mock.
6. Tambahkan test untuk schema dan health endpoint.

Contoh perintah:

``` bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Kriteria selesai: - `GET /health` mengembalikan status sehat. -
Dokumentasi Swagger tersedia di `/docs`. - Request tidak valid ditolak
dengan HTTP 422.

### Tahap 2 --- Definisikan schema STAR dan aturan ekstraksi

**Tujuan:** memastikan model tahu informasi apa yang harus dicari.

Buat definisi operasional:

  -----------------------------------------------------------------------
  Dimensi                 Yang dicari             Contoh bukti
  ----------------------- ----------------------- -----------------------
  Situation               Konteks, kondisi,       "Proyek terlambat
                          masalah, pihak terkait  karena dua anggota
                                                  tim..."

  Task                    Tanggung jawab, target, "Saya bertanggung jawab
                          peran kandidat          mengatur ulang
                                                  jadwal..."

  Action                  Tindakan spesifik yang  "Saya membuat pembagian
                          dilakukan kandidat      tugas dan rapat
                                                  harian..."

  Result                  Hasil, perubahan,       "Pekerjaan selesai dua
                          dampak, angka,          hari sebelum
                          pembelajaran            tenggat..."
  -----------------------------------------------------------------------

Aturan penting: - Bedakan tindakan kandidat dari tindakan tim/orang
lain. - Jangan menganggap "kami" sebagai kontribusi personal tanpa
konteks. - Jangan menyimpulkan hasil hanya dari tindakan. - Angka hanya
boleh dicantumkan jika disebut dalam transkrip. - Satu kutipan dapat
mendukung lebih dari satu dimensi jika memang relevan. - Jangan memaksa
semua dimensi memiliki evidence. - Pertanyaan interview boleh dipakai
sebagai konteks, tetapi jangan dianggap sebagai bukti jawaban kandidat.

Output: - Dokumen definisi STAR. - Prompt versi pertama. - Minimal 10
contoh jawaban untuk uji coba.

Kriteria selesai: - Developer dan reviewer manusia memiliki pemahaman
yang sama tentang setiap dimensi. - Contoh jawaban mencakup jawaban
lengkap, parsial, ambigu, dan tanpa hasil.

### Tahap 3 --- Implementasikan LLM extractor

**Tujuan:** menghasilkan kandidat bukti STAR dalam format terstruktur.

Pekerjaan: 1. Buat interface `LLMClient` dengan method untuk meminta
ekstraksi. 2. Buat adapter untuk provider yang dipilih. 3. Buat
`prompt_builder.py`. 4. Minta model mengembalikan JSON sesuai schema. 5.
Parse hasil model ke Pydantic. 6. Tangani timeout, rate limit, malformed
JSON, dan provider error. 7. Jangan memasukkan API key ke source code.

Instruksi inti pada prompt: - Berperan sebagai analis bukti jawaban
interview. - Ekstrak hanya informasi eksplisit dari transkrip. - Kutip
teks sumber secara verbatim. - Jangan memperbaiki atau menulis ulang
kutipan. - Jika tidak ada bukti, kembalikan array kosong dan jelaskan
informasi yang belum tersedia. - Jangan memberi skor kandidat. -
Kembalikan JSON sesuai schema dan tanpa teks tambahan.

Kriteria selesai: - Minimal 10 contoh jawaban dapat diproses. - Output
selalu bisa diparse atau menghasilkan error yang tertangani. - Model
tidak diminta menentukan skor akhir.

### Tahap 4 --- Bangun quote validator

**Tujuan:** mencegah model menghasilkan kutipan yang tidak ada pada
sumber.

Pekerjaan: 1. Buat fungsi normalisasi khusus untuk pencocokan, misalnya
normalisasi whitespace dan casefold. 2. Cocokkan setiap kutipan dengan
transkrip. 3. Jika kutipan ditemukan, tandai `verified=true`. 4. Jika
tidak ditemukan, jangan diam-diam mengubah kutipan agar lolos. 5. Tandai
evidence sebagai invalid atau buang dari evidence yang dapat dipakai,
sambil menambahkan warning. 6. Simpan kutipan asli yang dihasilkan model
untuk debugging sesuai kebijakan privasi proyek.

Catatan: - Normalisasi hanya untuk proses pencocokan; teks transkrip
asli harus tetap dipertahankan. - Jangan menggunakan semantic similarity
sebagai pengganti pemeriksaan kutipan verbatim. - Pencocokan fuzzy dapat
dipertimbangkan kemudian, tetapi hasil fuzzy harus diberi label dan
tidak boleh dianggap sama dengan verifikasi exact match. - Offset
karakter hanya diisi jika benar-benar dihitung terhadap transkrip asli.
Jika belum, gunakan `null`.

Contoh pseudocode:

``` python
def verify_quote(transcript: str, quote: str) -> bool:
    normalized_transcript = normalize_for_match(transcript)
    normalized_quote = normalize_for_match(quote)

    if not normalized_quote:
        return False

    return normalized_quote in normalized_transcript
```

Kriteria selesai: - Kutipan yang tidak ada di transkrip gagal
validasi. - Kutipan yang ada lolos validasi. - Test mencakup perbedaan
kapitalisasi dan whitespace. - Validator tidak mengubah transkrip
sumber.

### Tahap 5 --- Status classifier dan output final

**Tujuan:** menentukan apakah bukti untuk setiap dimensi cukup untuk
diteruskan.

Pekerjaan: 1. Hanya hitung evidence yang relevan dan lolos quote
validation. 2. Tentukan status `SUPPORTED`, `PARTIAL`, atau
`INSUFFICIENT_EVIDENCE`. 3. Jika seluruh output model gagal validasi,
tandai request sebagai gagal/invalid sesuai error contract. 4. Tambahkan
daftar informasi yang masih perlu diklarifikasi. 5. Sertakan
`prompt_version`, `model`, dan `extractor_version`.

Catatan: - Aturan status harus deterministik dan dapat dites. - Jangan
memakai confidence score buatan model sebagai satu-satunya dasar
status. - Kriteria `PARTIAL` perlu disepakati tim dan diuji dengan
contoh berlabel manusia.

Kriteria selesai: - Status sama untuk input dan konfigurasi yang sama. -
Evidence invalid tidak dihitung sebagai evidence pendukung. - Tidak ada
skor akhir kandidat dalam response extractor.

### Tahap 6 --- Dataset kecil dan evaluasi manual

**Tujuan:** mengetahui apakah extractor benar-benar berguna, bukan hanya
menghasilkan JSON yang terlihat bagus.

Mulai dengan sekitar 20--30 contoh untuk iterasi awal jika sumber daya
terbatas. Target berikutnya dapat ditingkatkan menjadi 100--200 contoh
yang dianotasi manusia. Jumlah tersebut berguna untuk evaluasi awal,
tetapi belum otomatis cukup untuk mengklaim model tervalidasi atau untuk
fine-tuning yang andal.

Buat dataset dengan variasi: - Jawaban lengkap STAR. - Situation dan
Task jelas, Action lemah. - Action jelas, Result tidak disebutkan. -
Jawaban sangat pendek. - Jawaban bertele-tele. - Jawaban dengan kata
ganti "kami". - Jawaban yang memuat angka. - Jawaban yang tidak relevan
dengan pertanyaan. - Bahasa Indonesia informal/campuran istilah Inggris.

Anotasi manual: - Tandai kutipan untuk S/T/A/R. - Tandai jika tidak ada
evidence. - Catat apakah kontribusi kandidat jelas atau bercampur dengan
tim. - Minta reviewer kedua memeriksa sebagian contoh untuk mengukur
konsistensi anotasi.

Metrik evaluasi awal: - **Quote validity rate:** persentase kutipan
hasil extractor yang benar-benar ada di transkrip. - **Evidence
precision:** dari evidence yang diekstrak, berapa yang dinilai relevan
oleh annotator. - **Evidence recall:** dari evidence yang ditandai
annotator, berapa yang berhasil ditemukan extractor. - **Dimension
classification accuracy:** ketepatan pengelompokan evidence ke
S/T/A/R. - **Unsupported claim rate:** jumlah klaim yang tidak didukung
sumber.

Kriteria awal yang disarankan: - Quote validity rate harus 100% untuk
evidence yang ditandai `verified`. - Tidak ada klaim angka/hasil yang
tidak ada di transkrip. - Lakukan review manusia pada contoh yang gagal;
jangan hanya mengejar satu angka agregat.

### Tahap 7 --- Integrasi dengan Node.js backend

**Tujuan:** membuat backend utama dapat menggunakan extractor.

Endpoint internal yang disarankan:

``` http
POST /internal/ai/v1/evidence/extract
Content-Type: application/json
```

Pekerjaan: 1. Backend Node.js mengirim pertanyaan dan transkrip. 2.
Python memvalidasi request. 3. Python menjalankan ekstraksi dan
validasi. 4. Python mengembalikan JSON sesuai kontrak. 5. Node.js
menyimpan hasil sesuai data model backend. 6. Node.js meneruskan
evidence ke scoring service/module setelah rubrik disepakati.

Tanggung jawab: - **Node.js:** authentication, authorization, interview
session, ownership data, orchestration, persistence, report API. -
**Python:** extraction, validation, AI-specific processing, model/prompt
metadata. - Jangan membuat Python menulis langsung ke database utama
pada MVP.

Perhatikan: - Timeout dan retry harus dibatasi. - Jangan retry tanpa
batas untuk error permanen. - Jangan mengirim data pribadi yang tidak
dibutuhkan. - Terapkan logging yang tidak membocorkan transkrip atau
data sensitif. - Gunakan internal network/authentication antar-service
sesuai deployment.

Kriteria selesai: - Node.js dapat memanggil endpoint Python. - Contract
test berhasil. - Error dari AI service ditangani backend tanpa merusak
state interview.

### Tahap 8 --- Hardening dan dokumentasi

Pekerjaan: 1. Tambahkan test untuk provider timeout dan malformed
output. 2. Tambahkan request ID untuk tracing. 3. Tambahkan rate limit
atau batas ukuran request di lapisan yang sesuai. 4. Pastikan secrets
tidak masuk Git. 5. Dokumentasikan model dan prompt version. 6.
Dokumentasikan keterbatasan Bahasa Indonesia dan jenis jawaban yang
belum tertangani. 7. Pastikan data transkrip dan log mengikuti kebijakan
retensi/privasi INKARIER.

Kriteria selesai: - Setup dapat diulang oleh anggota tim lain. - Test
suite berjalan. - README menjelaskan cara menjalankan, konfigurasi,
endpoint, dan keterbatasan.

------------------------------------------------------------------------

## 8. Prompt awal untuk STAR extractor

Simpan sebagai `prompts/star_extraction_v1.txt`. Adaptasikan dengan
provider yang dipakai dan gunakan structured output jika tersedia.

``` text
Anda adalah analis bukti jawaban interview kerja.

Tugas Anda adalah mengekstrak bukti eksplisit dari TRANSKRIP kandidat ke empat dimensi:
- situation: konteks, kondisi, atau masalah.
- task: tanggung jawab, peran, atau target kandidat.
- action: tindakan spesifik yang dilakukan kandidat.
- result: hasil, dampak, perubahan, atau pembelajaran.

ATURAN WAJIB:
1. Gunakan hanya informasi yang dinyatakan secara eksplisit dalam transkrip.
2. Setiap evidence harus memiliki quote yang disalin persis dari transkrip.
3. Jangan membuat kutipan, angka, hasil, konteks, atau tanggung jawab.
4. Jangan menganggap tindakan tim sebagai tindakan kandidat tanpa bukti kontribusi personal.
5. Jangan menyimpulkan Result hanya karena kandidat telah melakukan Action.
6. Jika dimensi tidak memiliki bukti cukup, kembalikan evidence kosong dan jelaskan informasi yang belum tersedia.
7. Pertanyaan interview adalah konteks, bukan bukti jawaban kandidat.
8. Jangan memberi skor, ranking, atau penilaian kepribadian.
9. Jangan menambahkan informasi dari pengetahuan umum.
10. Kembalikan hanya objek JSON sesuai schema yang diberikan.

PERTANYAAN:
{{question}}

BAHASA:
{{language}}

TRANSKRIP:
{{transcript}}
```

**Penting:** prompt bukan pengganti validator. Semua kutipan tetap harus
diperiksa oleh kode Python.

------------------------------------------------------------------------

## 9. API contract

### `GET /health`

Response:

``` json
{
  "status": "ok",
  "service": "inkarier-ai"
}
```

### `POST /internal/ai/v1/evidence/extract`

Request: mengikuti schema pada bagian 6.1.

Response: - `200`: ekstraksi berhasil, termasuk bila beberapa dimensi
`INSUFFICIENT_EVIDENCE`. - `422`: request tidak valid. - `502` atau
error terkontrol: provider LLM gagal memberikan output yang dapat
diproses. - `503`: service/provider sementara tidak tersedia, jika
memang sesuai kondisi.

Gunakan error response yang konsisten, misalnya:

``` json
{
  "error": {
    "code": "LLM_PROVIDER_ERROR",
    "message": "Evidence extraction provider is temporarily unavailable.",
    "request_id": "req-001"
  }
}
```

Jangan mengirim stack trace atau secret ke client.

------------------------------------------------------------------------

## 10. Environment variables

Contoh `.env.example`:

``` env
APP_ENV=development
APP_NAME=inkarier-ai
LOG_LEVEL=INFO

LLM_PROVIDER=your_provider
LLM_MODEL=your_model_name
LLM_API_KEY=replace_me
LLM_TIMEOUT_SECONDS=30

EXTRACTOR_VERSION=0.1.0
PROMPT_VERSION=star_extraction_v1
```

`.env` harus masuk `.gitignore`. Commit hanya `.env.example` dengan
placeholder.

------------------------------------------------------------------------

## 11. Testing checklist

### Unit test

-   [ ] Pydantic menerima request valid.
-   [ ] Pydantic menolak transkrip kosong.
-   [ ] Normalisasi whitespace bekerja.
-   [ ] Quote exact match lolos.
-   [ ] Quote yang dibuat-buat gagal.
-   [ ] Evidence invalid tidak masuk hitungan status.
-   [ ] Dimensi tanpa evidence menjadi `INSUFFICIENT_EVIDENCE`.
-   [ ] Prompt memasukkan pertanyaan dan transkrip dengan benar.

### Integration test

-   [ ] `GET /health` berhasil.
-   [ ] Endpoint extract menerima request valid.
-   [ ] Endpoint mengembalikan schema yang benar.
-   [ ] Provider timeout ditangani.
-   [ ] Malformed JSON ditangani.
-   [ ] Provider error tidak membocorkan API key.
-   [ ] Mock LLM dapat digunakan agar test tidak bergantung pada biaya
    API.

### Quality test

-   [ ] Tidak ada quote yang ditandai verified tetapi tidak ada di
    transkrip.
-   [ ] Result tidak diisi berdasarkan asumsi.
-   [ ] Kontribusi individu dibedakan dari kontribusi tim.
-   [ ] Jawaban parsial tidak dipaksa menjadi STAR lengkap.
-   [ ] Bahasa Indonesia informal tetap dapat diproses.

------------------------------------------------------------------------

## 12. Risiko teknis dan mitigasi

  -------------------------------------------------------------------------
  Risiko                  Dampak                  Mitigasi
  ----------------------- ----------------------- -------------------------
  LLM mengarang kutipan   Evidence palsu          Quote validator wajib

  LLM salah               Analisis keliru         Dataset anotasi dan
  mengelompokkan STAR                             review

  Jawaban memakai "kami"  Kontribusi individu     Tandai ambiguitas; jangan
                          ambigu                  mengasumsikan

  Result tidak disebutkan Model mengisi hasil     `INSUFFICIENT_EVIDENCE`
                          sendiri                 

  Output bukan JSON       API gagal               Structured output +
                                                  Pydantic validation

  Provider lambat/down    Interview tertunda      Timeout, retry terbatas,
                                                  error terkontrol

  API key bocor           Penyalahgunaan akun     Environment variables dan
                                                  secret management

  Model sulit dijalankan  Waktu setup terbuang    Mulai CPU/API; cloud GPU
  di RX 580                                       bila diperlukan

  Dataset terlalu kecil   Klaim kualitas tidak    Laporkan keterbatasan dan
                          valid                   tambah anotasi
  -------------------------------------------------------------------------

------------------------------------------------------------------------

## 13. Rencana pengerjaan yang realistis

Perkiraan untuk satu developer pemula, dengan asumsi fokus pada MVP dan
akses model/API tersedia:

  -----------------------------------------------------------------------
  Sprint                  Fokus                   Deliverable
  ----------------------- ----------------------- -----------------------
  1                       Python environment,     Service skeleton +
                          FastAPI, Pydantic       health endpoint

  2                       STAR schema, prompt,    Extractor menghasilkan
                          LLM call                JSON

  3                       Quote validator, status Evidence tervalidasi
                          classifier              

  4                       Dataset contoh, pytest, Laporan hasil evaluasi
                          evaluasi manual         awal

  5                       Integrasi Node.js dan   Endpoint dapat dipakai
                          dokumentasi             backend
  -----------------------------------------------------------------------

Estimasi waktu dapat berubah tergantung pengalaman Python, akses
provider, dan kompleksitas integrasi. Jangan menganggap jadwal ini
sebagai komitmen tanpa memeriksa kapasitas tim.

------------------------------------------------------------------------

## 14. Definition of Done MVP

MVP dapat dianggap selesai jika:

-   [ ] FastAPI service dapat dijalankan secara lokal.
-   [ ] Endpoint extraction menerima pertanyaan dan transkrip.
-   [ ] Output berformat JSON sesuai schema.
-   [ ] Evidence memiliki kutipan sumber.
-   [ ] Kutipan diverifikasi oleh validator Python.
-   [ ] Evidence yang tidak cukup diberi status yang tepat.
-   [ ] Extractor tidak mengeluarkan skor akhir.
-   [ ] Ada unit test dan integration test.
-   [ ] Ada dataset contoh dan evaluasi manual awal.
-   [ ] Node.js backend dapat memanggil endpoint.
-   [ ] Model version dan prompt version tercatat.
-   [ ] README dan `.env.example` tersedia.

------------------------------------------------------------------------

## 15. Instruksi siap-tempel untuk Antigravity AI Agent

Salin instruksi berikut sebagai task utama agent. Agent harus bekerja
bertahap, bukan membuat seluruh sistem sekaligus tanpa verifikasi.

### SYSTEM / PROJECT TASK

Anda bertindak sebagai senior Python backend engineer yang membantu
mengimplementasikan komponen AI untuk proyek INKARIER. Saya adalah
developer pemula di bidang AI/ML. Bimbing implementasi secara bertahap,
jelaskan keputusan teknis dengan bahasa sederhana, dan jangan
mengasumsikan saya sudah memahami konsep ML.

**Project:** STAR Evidence Extractor\
**Tujuan:** membuat Python FastAPI service untuk mengekstrak evidence
Situation, Task, Action, Result dari transkrip interview Bahasa
Indonesia.

**Arsitektur:** - Main backend adalah Node.js/Express. - Python/FastAPI
hanya AI service internal. - Node.js mengirim transkrip melalui REST
API. - Python mengembalikan structured JSON. - Python tidak mengakses
atau menulis langsung ke PostgreSQL pada MVP.

**Batasan produk:** - Jangan training model dari nol. - Jangan
fine-tuning pada tahap awal. - Gunakan pretrained LLM melalui adapter
yang dapat diganti. - Jangan implementasikan audio/STT pada task ini. -
Jangan implementasikan final candidate scoring. - Jangan menambahkan
database, message broker, vector database, atau agent framework tanpa
kebutuhan yang jelas. - Jangan menganggap RX 580 kompatibel dengan
CUDA/ROCm modern. Pastikan solusi awal dapat berjalan pada CPU atau
melalui API.

**Persyaratan kualitas:** 1. Evidence harus memiliki quote yang
benar-benar berasal dari transkrip. 2. Implementasikan quote validator
di Python. 3. Jangan mengarang angka, hasil, tindakan, atau konteks. 4.
Jika evidence tidak cukup, gunakan `INSUFFICIENT_EVIDENCE`. 5. Pisahkan
extraction, validation, status classification, API route, schema, dan
LLM provider. 6. Gunakan Pydantic untuk schema. 7. Gunakan pytest untuk
test. 8. Simpan prompt sebagai file terpisah dan beri version. 9. Jangan
hardcode API key. 10. Jangan log isi transkrip secara default. 11.
Jangan membuat final score atau ranking kandidat. 12. Setiap error harus
memiliki bentuk response yang konsisten.

### Cara kerja agent

Kerjakan fase berikut secara berurutan:

**Phase 1 --- Inspect & Plan** - Periksa repository yang sedang
terbuka. - Jangan menghapus atau menimpa file yang sudah ada tanpa
menjelaskan dampaknya. - Tampilkan struktur proyek saat ini. - Usulkan
struktur file dan daftar file yang akan dibuat/diubah. - Identifikasi
keputusan yang belum diketahui. - Ajukan pertanyaan hanya jika keputusan
tersebut benar-benar memblokir implementasi. - Jangan mulai menulis
seluruh kode sebelum rencana disetujui.

**Phase 2 --- Project Skeleton** - Siapkan struktur folder. - Buat
konfigurasi, FastAPI app, health endpoint, Pydantic request/response
schema. - Tambahkan requirements dan `.env.example`. - Tambahkan
`.gitignore`. - Jalankan test dan perbaiki error.

**Phase 3 --- Extraction Core** - Buat LLM interface/adapter. - Buat
prompt STAR versi 1. - Buat extractor service. - Gunakan mock provider
untuk test. - Integrasikan provider nyata hanya setelah konfigurasi
provider disepakati. - Validasi output terhadap Pydantic schema.

**Phase 4 --- Evidence Validation** - Implementasikan quote validator. -
Implementasikan status classifier. - Pastikan evidence invalid tidak
dianggap valid. - Tambahkan test untuk quote yang tidak ditemukan,
whitespace, kapitalisasi, evidence parsial, dan missing Result.

**Phase 5 --- API Integration** - Buat
`POST /internal/ai/v1/evidence/extract`. - Pastikan HTTP status dan
error contract konsisten. - Tambahkan integration test. - Dokumentasikan
contoh request dan response.

**Phase 6 --- Evaluation** - Buat minimal 10 sample jawaban beragam
untuk smoke test. - Siapkan format anotasi manusia. - Hitung quote
validity rate dan review evidence precision secara manual. - Jangan
mengklaim model akurat tanpa evaluasi yang memadai. - Catat failure
cases dan rekomendasi perbaikan.

**Phase 7 --- Handover** - Perbarui README. - Jelaskan cara install,
konfigurasi, menjalankan service, menjalankan test, dan memanggil
endpoint. - Tampilkan daftar file yang berubah. - Tampilkan hasil test
yang benar-benar dijalankan. - Catat keterbatasan dan pekerjaan
berikutnya.

### Aturan interaksi agent

-   Kerjakan satu fase pada satu waktu.
-   Sebelum mengubah banyak file, tampilkan rencana singkat.
-   Setelah tiap fase, jalankan test yang relevan dan laporkan hasil
    aktual.
-   Jangan mengarang hasil test atau mengklaim command berhasil jika
    belum dijalankan.
-   Jika ada error, jelaskan penyebab dan solusi sebelum melanjutkan.
-   Utamakan kode yang sederhana, mudah dibaca, dan mudah dipelajari.
-   Tambahkan type hints dan docstrings pada fungsi inti.
-   Jangan menambah dependency tanpa alasan.
-   Jangan mengubah kontrak API tanpa menjelaskan dampaknya terhadap
    Node.js backend.

**Mulai sekarang hanya lakukan Phase 1 --- Inspect & Plan. Jangan
langsung implementasikan semua fase.**

------------------------------------------------------------------------

## 16. Langkah pertama yang harus saya lakukan

1.  Buka folder repository INKARIER AI di Antigravity.
2.  Tempel bagian **"Instruksi siap-tempel untuk Antigravity AI Agent"**
    sebagai task.
3.  Pastikan agent hanya melakukan Phase 1 terlebih dahulu.
4.  Review rencana file dan keputusan teknis yang diajukan agent.
5.  Setelah rencana masuk akal, minta agent mengerjakan Phase 2.
6.  Buat API key provider LLM hanya jika tim sudah memilih provider;
    simpan di `.env` lokal.
7.  Jangan mulai dari fine-tuning atau setup GPU. Fokus dahulu pada alur
    teks → evidence STAR → quote validation → JSON.

**Rekomendasi utama:** keberhasilan MVP bukan diukur dari seberapa
canggih model yang dipakai, melainkan dari apakah setiap evidence dapat
ditelusuri ke kalimat asli kandidat, apakah informasi yang tidak
disebutkan tetap dibiarkan kosong, dan apakah hasilnya konsisten untuk
dipakai backend INKARIER.
