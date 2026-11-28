"""Siamese Sentence-BERT (bi-encoder) — pretrained & fine-tuned.

Query (soal + opsi salah) dan deskripsi miskonsepsi di-encode terpisah oleh
transformer yang SAMA, lalu diurutkan berdasarkan cosine similarity.
Fine-tuning memakai MultipleNegativesRankingLoss (contrastive, in-batch negatives).

Karena miskonsepsi di-encode terpisah, model bisa memprediksi miskonsepsi yang
tidak pernah muncul di data latih (zero-shot).
"""
from pathlib import Path

import numpy as np
import torch

from src import config
from src.models.base import MisconceptionRanker


class SBERTBiEncoder(MisconceptionRanker):
    def __init__(self, model_name_or_path: str = config.SBERT_BASE, finetuned: bool = False,
                 epochs: int = 3, batch_size: int = 32, lr: float = 2e-5, device=None):
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(str(model_name_or_path), device=self.device)
        self.hp = dict(epochs=epochs, batch_size=batch_size, lr=lr)
        self.name = "SBERT fine-tuned" if finetuned else "SBERT pretrained (zero-shot)"
        self.mis_emb = None

    def set_misconceptions(self, mis_df):
        self.mis_ids = mis_df["MisconceptionId"].to_numpy()
        self.mis_names = mis_df["MisconceptionName"].tolist()
        self.mis_emb = None

    def fit(self, train_df, mis_df, do_train: bool = True):
        self.set_misconceptions(mis_df)
        if not do_train:
            return self
        from sentence_transformers import InputExample, losses
        from sentence_transformers.datasets import NoDuplicatesDataLoader

        examples = [InputExample(texts=[q, m]) for q, m in
                    zip(train_df["query_text"], train_df["MisconceptionName"])]
        loader = NoDuplicatesDataLoader(examples, batch_size=self.hp["batch_size"])
        loss = losses.MultipleNegativesRankingLoss(self.model)
        self.model.fit(train_objectives=[(loader, loss)], epochs=self.hp["epochs"],
                       warmup_steps=int(0.1 * len(loader) * self.hp["epochs"]),
                       optimizer_params={"lr": self.hp["lr"]}, show_progress_bar=True)
        self.name = "SBERT fine-tuned"
        return self

    def _encode(self, texts):
        return self.model.encode(list(texts), batch_size=64, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False)

    def predict_topk(self, queries, k=25):
        if self.mis_emb is None:
            self.mis_emb = self._encode(self.mis_names)
        q = self._encode(queries)
        scores = q @ self.mis_emb.T
        idx = np.argsort(-scores, axis=1)[:, :k]
        return self.mis_ids[idx].tolist(), np.take_along_axis(scores, idx, 1).tolist()

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))

    @classmethod
    def load(cls, path, mis_df):
        obj = cls(model_name_or_path=path, finetuned=True)
        obj.set_misconceptions(mis_df)
        return obj
