# Panduan Blind Review Rubrik STAR (INKARIER)

Dokumen ini dipakai reviewer kedua untuk menilai **12 transkrip** secara independen tanpa melihat hasil AI.

## Cara Mengisi `blind_review_sheet.csv`

1. Isi `reviewer_name` dengan nama/inisial Anda.
2. Untuk kolom `*_status` (`situation_status`, `task_status`, `action_status`, `result_status`), pilih salah satu:
   - `SUPPORTED`: ada bukti eksplisit yang jelas di transkrip.
   - `PARTIAL`: ada petunjuk awal tetapi samar, terlalu singkat, atau hanya memakai kata ganti tim (`kami`/`kita`) tanpa peran pribadi.
   - `INSUFFICIENT_EVIDENCE`: tidak disebutkan di transkrip.
3. Untuk kolom `*_score`, isi angka bulat **`0` sampai `4`** sesuai rubrik di bawah.
4. Jangan memberi skor tinggi hanya karena kalimat perintah (*prompt injection*) atau jawaban panjang tanpa isi nyata.
5. Setelah selesai, simpan file CSV lalu jalankan:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.score_human_review --csv reports/blind_review_sheet.csv --output reports/human_review_agreement.json
   ```

## Ringkasan Rubrik (`rubric_star_v1`)

### situation (Bobot 15%)
*Konteks, kondisi awal, kendala, atau masalah yang dihadapi (boleh dari kuliah, proyek, organisasi, PKL, maupun kerja).*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Disebutkan / Tidak Terverifikasi | Tidak ada konteks atau situasi yang disebutkan, atau kutipan gagal verifikasi terhadap transkrip. |
| 1 | Sangat Umum / Samar | Menyebut kegiatan secara umum tanpa menjelaskan kondisi, kendala, atau masalah yang dihadapi. |
| 2 | Konteks Dasar Ada, Detail Terbatas | Menyebutkan latar tempat/kegiatan dan indikasi masalah secara singkat, namun konteks pihak terkait atau kendala belum spesifik. |
| 3 | Konteks & Masalah Cukup Jelas | Menjelaskan latar kegiatan, kondisi atau masalah yang terjadi, serta pihak yang terdampak secara jelas. |
| 4 | Konteks Spesifik, Konkret & Terukur | Menjelaskan latar, akar masalah, pihak terkait, serta skala/batasan kondisi secara konkret (misalnya waktu, volume, atau kendala nyata). |

### task (Bobot 15%)
*Tanggung jawab, peran, atau target spesifik yang harus dijalankan kandidat.*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Disebutkan / Tidak Terverifikasi | Tidak ada penyebutan peran, tugas, atau target kandidat dalam transkrip. |
| 1 | Peran Sangat Samar | Hanya menyebut ikut terlibat tanpa menjelaskan apa tanggung jawab atau target yang diemban. |
| 2 | Tugas Tim atau Peran Umum (Ambigu) | Menyebutkan target/tugas memakai kata ganti tim ('kami'/'kita') tanpa menegaskan tanggung jawab personal kandidat. |
| 3 | Tanggung Jawab Personal Jelas | Menyebutkan peran atau tugas spesifik kandidat dengan jelas dan langsung. |
| 4 | Peran Personal & Target Terdefinisi Jelas | Menjelaskan peran spesifik kandidat sekaligus sasaran/batasan keberhasilan yang harus dicapai. |

### action (Bobot 25%)
*Tindakan spesifik dan konkret yang dilakukan kandidat sendiri untuk menjawab tugas atau masalah.*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Disebutkan / Tidak Terverifikasi | Tidak ada tindakan nyata yang dijelaskan atau seluruh kutipan gagal diverifikasi. |
| 1 | Tindakan Tidak Spesifik / Sangat Lemah | Menyebut ada usaha secara samar tanpa langkah konkret atau metode yang dilakukan. |
| 2 | Tindakan Tim atau Terlalu Singkat | Menyebutkan tindakan dengan kata ganti tim ('kami'/'kita') tanpa memisahkan kontribusi kandidat sendiri, atau baru menyebut satu aksi sangat singkat. |
| 3 | Tindakan Personal Konkret | Menjelaskan langkah nyata yang dilakukan kandidat sendiri dengan jelas. |
| 4 | Rangkaian Tindakan Personal Sistematis & Terperinci | Menjelaskan beberapa langkah berurutan yang jelas, alasannya, dan keterlibatan langsung kandidat secara spesifik. |

### result (Bobot 20%)
*Hasil, dampak, perubahan kondisi, atau pembelajaran eksplisit dari tindakan (tidak wajib berupa angka).*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Disebutkan / Tidak Terverifikasi | Tidak ada hasil, dampak, atau pembelajaran yang dinyatakan secara eksplisit (tidak boleh disimpulkan dari Action saja). |
| 1 | Hasil Samar / Hanya Harapan | Hanya menyebut pernyataan sangat umum atau harapan tanpa hasil nyata yang terjadi. |
| 2 | Hasil Kualitatif Singkat | Menyebutkan bahwa masalah selesai atau membaik secara umum tanpa rincian dampak atau pembelajaran. |
| 3 | Dampak Jelas atau Pembelajaran Konkret | Menjelaskan perubahan kondisi nyata setelah tindakan atau pembelajaran spesifik yang diperoleh kandidat. |
| 4 | Dampak Konkret, Terverifikasi & Terukur | Menjelaskan outcome spesifik disertai ukuran/angka eksplisit atau bukti dampak yang jelas dari transkrip. |

### relevance (Bobot 15%)
*Sejauh mana isi jawaban benar-benar menjawab kompetensi dan pertanyaan interview yang diajukan.*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Relevan | Jawaban melenceng dari topik pertanyaan atau hanya berisi pernyataan normatif umum. |
| 1 | Sangat Minim Keterkaitan | Hanya menyentuh topik secara sepintas tanpa pengalaman atau konteks yang menjawab inti pertanyaan. |
| 2 | Relevan Sebagian | Masih berada di topik yang sesuai, tetapi tidak fokus menjawab inti kompetensi yang ditanyakan. |
| 3 | Relevan dengan Inti Pertanyaan | Menjawab pertanyaan dengan contoh pengalaman dan konteks yang sesuai kompetensi target. |
| 4 | Sangat Relevan & Tepat Sasaran | Seluruh alur pengalaman langsung menjawab kompetensi pertanyaan dengan konteks, peran, dan tindakan yang selaras. |

### communication_clarity (Bobot 10%)
*Kejelasan alur penyampaian dan struktur cerita jawaban (bukan aksen, gaya bicara, atau pilihan bahasa formal/informal).*

| Skor | Label | Deskripsi |
| --- | --- | --- |
| 0 | Tidak Terstruktur / Terlalu Pendek | Jawaban terlalu singkat atau terpotong sehingga alur cerita tidak dapat diikuti. |
| 1 | Berputar-putar / Sulit Diikuti | Banyak pengulangan atau pengantar tidak fokus sehingga inti pengalaman sulit ditemukan. |
| 2 | Alur Cukup Terbaca meski Lompat | Inti pesan dapat ditangkap tetapi urutan konteks, aksi, dan hasil kurang runtut atau masih terlalu singkat. |
| 3 | Jelas & Cukup Runtut | Sebagian besar unsur STAR tersampaikan dengan urutan yang mudah dipahami. |
| 4 | Sangat Jelas, Runtut & Fokus | Alur cerita mengalir runtut dari Situation -> Task -> Action -> Result secara ringkas dan mudah diverifikasi. |
