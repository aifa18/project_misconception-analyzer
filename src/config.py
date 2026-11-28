"""Konfigurasi global proyek (path, seed, nama model, hyperparameter default)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- Path ----
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

TRAIN_CSV = DATA_RAW / "train.csv"
MISCONCEPTION_CSV = DATA_RAW / "misconception_mapping.csv"
TEST_CSV = DATA_RAW / "test.csv"  # 3 soal contoh tanpa label, hanya untuk demo

LONG_TRAIN = DATA_PROCESSED / "train_long.csv"   # 1 baris = 1 distraktor (split train)
LONG_VAL = DATA_PROCESSED / "val_long.csv"       # 1 baris = 1 distraktor (split validasi)
QUESTIONS_WIDE = DATA_PROCESSED / "questions.csv"  # 1 baris = 1 soal + kolom split (untuk aplikasi)

# ---- Eksperimen ----
SEED = 42
VAL_SIZE = 0.2            # proporsi soal (bukan baris) untuk validasi
EVAL_KS = (1, 3, 5, 10, 25)
MAIN_K = 3                # metrik utama: MAP@3
RETRIEVE_K = 25           # jumlah kandidat tahap-1 sebelum reranking

# ---- Model pretrained (HuggingFace) ----
SBERT_BASE = "sentence-transformers/all-MiniLM-L6-v2"   # alternatif: "BAAI/bge-small-en-v1.5"
CROSS_BASE = "microsoft/deberta-v3-small"               # alternatif: "roberta-base"

# ---- Folder output model ----
TFIDF_SIM_DIR = MODELS_DIR / "tfidf_sim"
TFIDF_CLF_DIR = MODELS_DIR / "tfidf_clf"
BILSTM_DIR = MODELS_DIR / "bilstm_dual"
SBERT_FT_DIR = MODELS_DIR / "sbert_finetuned"
CROSS_FT_DIR = MODELS_DIR / "cross_encoder"
