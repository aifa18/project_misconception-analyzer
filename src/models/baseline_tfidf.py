"""Baseline klasik.

1. TfidfSimilarity   : unsupervised — cosine similarity TF-IDF antara query dan
                       deskripsi miskonsepsi (bisa memprediksi miskonsepsi unseen).
2. TfidfClassifier   : supervised — TF-IDF + Logistic Regression / Ridge
                       (hanya bisa memprediksi kelas yang muncul di train).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics.pairwise import linear_kernel

from src.models.base import MisconceptionRanker


def _topk(scores: np.ndarray, k: int):
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, idx, axis=1).argsort(axis=1)[:, ::-1]
    idx = np.take_along_axis(idx, order, axis=1)
    return idx, np.take_along_axis(scores, idx, axis=1)


class TfidfSimilarity(MisconceptionRanker):
    name = "TF-IDF + Cosine"

    def __init__(self, ngram_range=(1, 2), min_df=1):
        self.vec = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df,
                                   sublinear_tf=True, stop_words="english")

    def fit(self, train_df, mis_df):
        self.mis_ids = mis_df["MisconceptionId"].to_numpy()
        corpus = pd.concat([train_df["query_text"], mis_df["MisconceptionName"]])
        self.vec.fit(corpus)
        self.mis_mat = self.vec.transform(mis_df["MisconceptionName"])
        return self

    def predict_topk(self, queries, k=25):
        q = self.vec.transform(queries)
        scores = linear_kernel(q, self.mis_mat)
        idx, sc = _topk(scores, k)
        return self.mis_ids[idx].tolist(), sc.tolist()

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path) / "model.joblib")

    @classmethod
    def load(cls, path, mis_df=None):
        return joblib.load(Path(path) / "model.joblib")


class TfidfClassifier(MisconceptionRanker):
    """TF-IDF + classifier linear. `clf='ridge'` jauh lebih cepat untuk ribuan kelas."""

    def __init__(self, clf: str = "ridge", C: float = 10.0, alpha: float = 1.0):
        self.clf_type = clf
        self.name = "TF-IDF + Ridge" if clf == "ridge" else "TF-IDF + LogReg"
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        if clf == "ridge":
            self.clf = RidgeClassifier(alpha=alpha)
        else:
            self.clf = LogisticRegression(C=C, max_iter=300)

    def fit(self, train_df, mis_df):
        X = self.vec.fit_transform(train_df["query_text"])
        self.clf.fit(X, train_df["MisconceptionId"].astype(int))
        self.classes = self.clf.classes_
        return self

    def predict_topk(self, queries, k=25):
        X = self.vec.transform(queries)
        scores = self.clf.decision_function(X)
        if scores.ndim == 1:
            scores = scores[:, None]
        idx, sc = _topk(np.asarray(scores), k)
        return self.classes[idx].tolist(), sc.tolist()

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path) / "model.joblib")

    @classmethod
    def load(cls, path, mis_df=None):
        return joblib.load(Path(path) / "model.joblib")
