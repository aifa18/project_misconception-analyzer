"""Cross-Encoder reranker (DeBERTa / RoBERTa).

Tahap 2 dari pipeline retrieve-then-rerank:
  1. bi-encoder (SBERT) mengambil top-N kandidat miskonsepsi (cepat)
  2. cross-encoder membaca pasangan [query ; kandidat] SEKALIGUS dan memberi skor
     relevansi yang lebih akurat (lebih lambat, maka hanya untuk N kandidat)

Training: pasangan positif (label benar) + hard negatives (kandidat salah
dengan skor tinggi dari bi-encoder), loss binary cross-entropy.
"""
from pathlib import Path

import numpy as np
import torch

from src import config
from src.models.base import MisconceptionRanker


class CrossEncoderReranker(MisconceptionRanker):
    def __init__(self, retriever: MisconceptionRanker, model_name_or_path: str = config.CROSS_BASE,
                 n_candidates: int = config.RETRIEVE_K, n_hard_neg: int = 5,
                 epochs: int = 2, batch_size: int = 16, lr: float = 2e-5, max_length: int = 256):
        from sentence_transformers import CrossEncoder
        self.retriever = retriever
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(str(model_name_or_path), num_labels=1,
                                  max_length=max_length, device=self.device)
        self.hp = dict(n_candidates=n_candidates, n_hard_neg=n_hard_neg,
                       epochs=epochs, batch_size=batch_size, lr=lr)
        self.name = f"{retriever.name} + Cross-Encoder rerank"

    def set_misconceptions(self, mis_df):
        self.id2name = dict(zip(mis_df["MisconceptionId"], mis_df["MisconceptionName"]))

    def fit(self, train_df, mis_df):
        from sentence_transformers import InputExample
        from torch.utils.data import DataLoader

        self.set_misconceptions(mis_df)
        queries = train_df["query_text"].tolist()
        cand_ids, _ = self.retriever.predict_topk(queries, k=self.hp["n_candidates"])
        examples = []
        for q, true_id, cands in zip(queries, train_df["MisconceptionId"], cand_ids):
            examples.append(InputExample(texts=[q, self.id2name[true_id]], label=1.0))
            negs = [c for c in cands if c != true_id][: self.hp["n_hard_neg"]]
            examples += [InputExample(texts=[q, self.id2name[c]], label=0.0) for c in negs]
        loader = DataLoader(examples, shuffle=True, batch_size=self.hp["batch_size"])
        self.model.fit(train_dataloader=loader, epochs=self.hp["epochs"],
                       warmup_steps=int(0.1 * len(loader) * self.hp["epochs"]),
                       optimizer_params={"lr": self.hp["lr"]}, show_progress_bar=True)
        return self

    def predict_topk(self, queries, k=25):
        cand_ids, _ = self.retriever.predict_topk(queries, k=self.hp["n_candidates"])
        pairs = [[q, self.id2name[c]] for q, cands in zip(queries, cand_ids) for c in cands]
        scores = np.asarray(self.model.predict(pairs, batch_size=64, show_progress_bar=False))
        scores = scores.reshape(len(queries), -1)
        out_ids, out_sc = [], []
        for cands, sc in zip(cand_ids, scores):
            order = np.argsort(-sc)[:k]
            out_ids.append([cands[i] for i in order])
            out_sc.append(sc[order].tolist())
        return out_ids, out_sc

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))

    @classmethod
    def load(cls, path, mis_df, retriever):
        obj = cls(retriever=retriever, model_name_or_path=path)
        obj.set_misconceptions(mis_df)
        return obj
