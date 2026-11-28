"""Predictor untuk aplikasi: memuat model terbaik yang tersedia di folder models/.

Urutan prioritas: SBERT + Cross-Encoder > SBERT fine-tuned > Bi-LSTM > TF-IDF.
Jika belum ada model terlatih sama sekali, TF-IDF similarity dilatih otomatis
(beberapa detik di CPU) supaya aplikasi tetap bisa jalan.
"""
import os

import pandas as pd

from src import config
from src.data.preprocess import load_raw
from src.data.text_utils import build_query_text


def _try(fn):
    try:
        return fn()
    except Exception as e:  # library belum terpasang / model belum ada
        print(f"[predictor] lewati: {e.__class__.__name__}: {e}")
        return None


def load_best_model(mis: pd.DataFrame, prefer: str = None):
    prefer = prefer or os.getenv("MODEL", "auto")

    def sbert():
        from src.models.sbert_biencoder import SBERTBiEncoder
        if not config.SBERT_FT_DIR.exists():
            raise FileNotFoundError(config.SBERT_FT_DIR)
        return SBERTBiEncoder.load(config.SBERT_FT_DIR, mis)

    def rerank():
        from src.models.cross_encoder_reranker import CrossEncoderReranker
        if not config.CROSS_FT_DIR.exists():
            raise FileNotFoundError(config.CROSS_FT_DIR)
        return CrossEncoderReranker.load(config.CROSS_FT_DIR, mis, retriever=sbert())

    def bilstm():
        from src.models.bilstm_dual_encoder import BiLSTMDualEncoder
        if not config.BILSTM_DIR.exists():
            raise FileNotFoundError(config.BILSTM_DIR)
        return BiLSTMDualEncoder.load(config.BILSTM_DIR, mis)

    def tfidf():
        from src.models.baseline_tfidf import TfidfSimilarity
        if config.TFIDF_SIM_DIR.exists():
            return TfidfSimilarity.load(config.TFIDF_SIM_DIR)
        tr = pd.read_csv(config.LONG_TRAIN)
        m = TfidfSimilarity().fit(tr, mis)
        m.save(config.TFIDF_SIM_DIR)
        return m

    order = {"rerank": [rerank], "sbert": [sbert], "bilstm": [bilstm], "tfidf": [tfidf]}
    chain = order.get(prefer, [rerank, sbert, bilstm, tfidf])
    for fn in chain + [tfidf]:
        m = _try(fn)
        if m is not None:
            print(f"[predictor] model aktif: {m.name}")
            return m
    raise RuntimeError("Tidak ada model yang bisa dimuat")


class MisconceptionPredictor:
    def __init__(self, prefer: str = None):
        if not config.LONG_TRAIN.exists():
            from src.data import preprocess
            preprocess.main()
        _, self.mis = load_raw()
        self.id2name = dict(zip(self.mis.MisconceptionId, self.mis.MisconceptionName))
        self.model = load_best_model(self.mis, prefer)

    @property
    def model_name(self):
        return self.model.name

    def diagnose(self, question: dict, letter: str, k: int = 3):
        """question = satu baris soal (dict) dari questions.csv."""
        correct = question["CorrectAnswer"]
        q = build_query_text(question["SubjectName"], question["ConstructName"],
                             question["QuestionText"], question[f"Answer{correct}Text"],
                             question[f"Answer{letter}Text"])
        ids, scores = self.model.predict_topk([q], k=k)
        return [{"misconception_id": int(i), "name": self.id2name.get(int(i), "?"), "score": float(s)}
                for i, s in zip(ids[0], scores[0])]
