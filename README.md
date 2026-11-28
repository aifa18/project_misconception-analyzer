# Multiple-Choice Distractor & Misconception Analyzer
**Deteksi Miskonsepsi Mahasiswa dari Pilihan Jawaban Salah**

Sistem diagnosis belajar otomatis: diberikan soal pilihan ganda dan opsi salah yang dipilih,
model memprediksi **miskonsepsi spesifik** di balik pilihan tersebut (Top-3, metrik MAP@3),
lalu aplikasi menampilkan kartu penjelasan koreksi.

Dataset: *Eedi — Mining Misconceptions in Mathematics* (Kaggle). Hanya `train.csv`,
`misconception_mapping.csv`, dan `test.csv` yang dipakai; `sample_submission.csv` tidak digunakan.

---

## Struktur proyek

```
misconception-analyzer/
├── data/
│   ├── raw/                    # dataset asli Eedi
│   │   ├── train.csv           # 1.869 soal + label miskonsepsi per opsi A–D
│   │   ├── misconception_mapping.csv   # katalog 2.587 miskonsepsi
│   │   └── test.csv            # 3 soal contoh tanpa label
│   └── processed/              # hasil preprocessing (dibuat otomatis)
│       ├── train_long.csv      # 1 baris = 1 opsi pengecoh (split train)
│       ├── val_long.csv        # 1 baris = 1 opsi pengecoh (split validasi) + kolom is_seen
│       └── questions.csv       # 1 baris = 1 soal + kolom split (untuk aplikasi kuis)
├── src/
│   ├── config.py               # path, seed, nama model pretrained
│   ├── data/
│   │   ├── text_utils.py       # pembersihan LaTeX/gambar, penyusunan teks input
│   │   └── preprocess.py       # wide → long, split per QuestionId
│   ├── models/
│   │   ├── base.py             # antarmuka bersama (fit / predict_topk / save / load)
│   │   ├── baseline_tfidf.py   # TF-IDF + Cosine, TF-IDF + Ridge/LogReg
│   │   ├── bilstm_dual_encoder.py   # Bi-LSTM Dual-Encoder (contrastive, dari nol)
│   │   ├── sbert_biencoder.py  # Siamese Sentence-BERT (pretrained & fine-tuned)
│   │   └── cross_encoder_reranker.py # DeBERTa/RoBERTa Cross-Encoder (rerank top-25)
│   ├── evaluation/metrics.py   # MAP@k, Recall@k
│   ├── inference/predictor.py  # memuat model terbaik untuk aplikasi
│   ├── eda.py                  # statistik & grafik dataset
│   └── run_experiments.py      # training + evaluasi semua model → results/
├── app/
│   ├── backend/
│   │   ├── main.py             # FastAPI: /api/quiz, /api/answer, /api/subjects, /api/info
│   │   └── explanations.py     # pembuat kartu penjelasan (template + override manual)
│   └── frontend/               # Diagnostic Quiz Portal (HTML/CSS/JS + KaTeX)
│       ├── index.html
│       ├── style.css
│       └── app.js
├── notebooks/train_colab.ipynb # training model DL di Google Colab (GPU)
├── models/                     # model terlatih (dibuat otomatis)
├── results/                    # tabel metrik, prediksi, grafik EDA
├── paper/outline_paper.md      # kerangka paper
└── requirements.txt
```

## Cara menjalankan

```bash
pip install -r requirements.txt

# 1. Preprocessing & EDA
python -m src.data.preprocess
python -m src.eda

# 2. Eksperimen (baseline bisa di CPU; model DL sebaiknya di Colab GPU)
python -m src.run_experiments --models tfidf_sim tfidf_ridge
python -m src.run_experiments --models bilstm sbert_pre sbert_ft rerank
python -m src.run_experiments --models tfidf_sim sbert_pre --no-meta   # ablation

# 3. Aplikasi
uvicorn app.backend.main:app --reload
# buka http://127.0.0.1:8000
```

Aplikasi otomatis memakai model terbaik yang ada di `models/`
(Cross-Encoder > SBERT fine-tuned > Bi-LSTM > TF-IDF). Bisa dipaksa lewat env var:
`MODEL=sbert uvicorn app.backend.main:app`.
Kalau belum ada model DL, aplikasi tetap jalan dengan TF-IDF.

## Desain eksperimen

| Komponen | Keputusan | Alasan |
|---|---|---|
| Unit sampel | 1 opsi pengecoh (bukan 1 soal) | label miskonsepsi melekat ke tiap opsi salah |
| Split | 80/20 per `QuestionId` | mencegah opsi dari soal yang sama bocor ke train & val |
| Formulasi | ranking/retrieval ke 2.587 deskripsi miskonsepsi | ~26% miskonsepsi di validasi tidak pernah muncul di train |
| Metrik utama | MAP@3 (+ MAP@1/25, Recall@k) | aplikasi menampilkan Top-3 diagnosis |
| Analisis | seen vs unseen, per topik, ablation metadata | menguji kemampuan generalisasi |

### Hasil awal baseline (CPU, split seed 42)

| Model | MAP@3 | Recall@25 | MAP@3 seen | MAP@3 unseen |
|---|---|---|---|---|
| TF-IDF + Cosine | 0.119 | 0.491 | 0.120 | 0.118 |
| TF-IDF + Ridge | 0.321 | 0.599 | 0.432 | **0.000** |

Ridge sama sekali tidak bisa memprediksi miskonsepsi yang tidak ada di data latih.
Inilah motivasi utama memakai encoder (Bi-LSTM / SBERT) yang mencocokkan teks ke deskripsi miskonsepsi.

## Catatan
- Kartu penjelasan dibuat otomatis dari deskripsi miskonsepsi + konsep soal. Kartu manual
  berbahasa Indonesia bisa ditambahkan di `data/explanations_id.json`
  (`{"<MisconceptionId>": {"judul": "...", "tips": "..."}}`).
- Sekitar 1/3 soal berisi gambar yang hanya tersedia alt-text-nya; alt-text dipakai sebagai input model
  dan ditampilkan sebagai kotak keterangan di kuis.
