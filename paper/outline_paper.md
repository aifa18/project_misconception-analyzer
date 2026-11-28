# Kerangka Paper

**Judul:** Multiple-Choice Distractor & Misconception Analyzer: Deteksi Miskonsepsi dari Pilihan
Jawaban Salah Menggunakan Deep Learning Berbasis Ranking

## Abstrak (±200 kata)
Masalah → metode (perbandingan TF-IDF, Bi-LSTM dual-encoder, SBERT, cross-encoder) → hasil MAP@3
terbaik → kontribusi (sistem diagnosis + portal kuis).

## 1. Pendahuluan
- Ujian pilihan ganda di pendidikan tinggi umumnya hanya dinilai benar/salah.
- Setiap opsi pengecoh dirancang untuk merepresentasikan kesalahan konsep tertentu, tapi informasi itu jarang dimanfaatkan.
- Pelabelan miskonsepsi manual mahal dan tidak konsisten.
- Rumusan masalah, tujuan, kontribusi.

## 2. Tinjauan Pustaka
- Diagnostic questions & miskonsepsi (Wang et al., 2020 — NeurIPS 2020 Education Challenge; kompetisi Eedi Mining Misconceptions, 2024).
- Intelligent Tutoring System & assessment analytics.
- Representasi teks: TF-IDF, RNN/Bi-LSTM, Transformer (BERT, RoBERTa, DeBERTa).
- Dense retrieval: Sentence-BERT (bi-encoder) vs cross-encoder; contrastive learning dengan in-batch negatives.

## 3. Dataset
- Sumber, isi file, statistik (`results/eda_summary.txt`).
- Grafik long-tail miskonsepsi, topik terbanyak, panjang input (`results/figures/`).
- Preprocessing: wide → long, pembersihan LaTeX & gambar, split per soal, penandaan seen/unseen.

## 4. Metodologi
- Formulasi sebagai masalah ranking (bukan klasifikasi biasa) + alasannya.
- 4.1 Baseline: TF-IDF + Cosine; TF-IDF + Ridge/LogReg.
- 4.2 Bi-LSTM Dual-Encoder (InfoNCE).
- 4.3 Sentence-BERT: zero-shot & fine-tuned (MultipleNegativesRankingLoss).
- 4.4 Cross-Encoder DeBERTa sebagai reranker (retrieve-then-rerank).
- 4.5 Metrik: MAP@k, Recall@k.

## 5. Hasil & Pembahasan
- Tabel utama semua model (`results/results.csv`).
- Seen vs unseen (zero-shot).
- Per topik (`results/per_subject_*.csv`).
- Ablation tanpa Subject/Construct.
- Analisis error: contoh kasus gagal dari `results/predictions_*.csv`.

## 6. Implementasi Sistem: Diagnostic Quiz Portal
- Arsitektur: frontend → FastAPI → model → kartu penjelasan.
- Screenshot alur kuis → diagnosis → ringkasan.

## 7. Penerapan Deep Learning di Pendidikan Tinggi
- **Dari skor ke diagnosis:** dosen tidak hanya melihat nilai, tapi juga sebaran miskonsepsi per kelas atau per topik.
- **Umpan balik instan dan personal** untuk mahasiswa saat latihan mandiri, tanpa menunggu dosen.
- **Remedial terarah:** materi koreksi dipilih berdasarkan miskonsepsi, bukan sekadar mengulang seluruh bab.
- **Analisis kualitas soal (item analysis):** opsi pengecoh yang tidak pernah dipilih atau tidak memetakan miskonsepsi jelas bisa diperbaiki.
- **Skalabilitas:** kelas besar dan MOOC/LMS (mis. integrasi dengan Moodle); pelabelan otomatis bank soal baru.
- **Kenapa deep learning:** memahami makna (semantik), bukan sekadar kecocokan kata; bisa mengenali miskonsepsi yang belum pernah dilihat (zero-shot).
- Keterbatasan: dataset matematika tingkat sekolah berbahasa Inggris; perlu adaptasi domain dan bahasa untuk mata kuliah di Indonesia; diagnosis bersifat probabilistik, bukan vonis.

## 8. Kesimpulan & Saran
- Ringkasan temuan.
- Saran: dataset berbahasa Indonesia, LLM untuk menghasilkan materi koreksi, data respons mahasiswa nyata, knowledge tracing.

## Referensi (cek ulang detail bibliografinya sebelum dikumpulkan)
- Wang, Z. et al. (2020). Instructions and Guide for Diagnostic Questions: The NeurIPS 2020 Education Challenge. arXiv:2007.12061.
- Eedi (2024). Eedi — Mining Misconceptions in Mathematics. Kaggle Competition.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
- He, P. et al. (2021). DeBERTa: Decoding-enhanced BERT with Disentangled Attention. ICLR.
- Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
