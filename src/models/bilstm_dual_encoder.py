"""Bi-LSTM Dual-Encoder (deep learning dari nol, tanpa pretrained transformer).

Arsitektur:
    query  -> Embedding -> BiLSTM -> mean pooling -> Linear -> vektor q
    misc   -> Embedding -> BiLSTM -> mean pooling -> Linear -> vektor m
    skor   = cosine(q, m) / temperature

Training: contrastive loss dengan in-batch negatives (InfoNCE) — miskonsepsi
pasangan lain di batch yang sama dianggap contoh negatif.
Encoder query & miskonsepsi berbagi bobot (siamese) secara default.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import MisconceptionRanker

TOKEN_RE = re.compile(r"[a-z]+|\d+|\\[a-z]+|[^\sa-z\d]")


def tokenize(text: str):
    return TOKEN_RE.findall(str(text).lower())


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, texts=None, min_freq=2, max_size=30000):
        self.itos = ["<pad>", "<unk>"]
        if texts is not None:
            cnt = Counter(t for s in texts for t in tokenize(s))
            for w, c in cnt.most_common(max_size):
                if c >= min_freq:
                    self.itos.append(w)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, max_len):
        ids = [self.stoi.get(t, self.UNK) for t in tokenize(text)][:max_len]
        return ids or [self.UNK]

    def __len__(self):
        return len(self.itos)


class LSTMEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim=200, hidden=256, out_dim=256, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden * 2, out_dim)

    def forward(self, ids, mask):
        x = self.drop(self.emb(ids))
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        m = mask.unsqueeze(-1).float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.proj(self.drop(pooled)), dim=-1)


class DualEncoder(nn.Module):
    def __init__(self, vocab_size, shared=True, **kw):
        super().__init__()
        self.q_enc = LSTMEncoder(vocab_size, **kw)
        self.m_enc = self.q_enc if shared else LSTMEncoder(vocab_size, **kw)


def _pad(batch):
    L = max(len(b) for b in batch)
    ids = torch.zeros(len(batch), L, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b)] = torch.tensor(b)
    return ids, (ids != 0)


class BiLSTMDualEncoder(MisconceptionRanker):
    name = "Bi-LSTM Dual-Encoder"

    def __init__(self, epochs=15, batch_size=64, lr=1e-3, temperature=0.05,
                 max_q_len=160, max_m_len=48, shared=True, device=None, seed=42, **enc_kw):
        self.hp = dict(epochs=epochs, batch_size=batch_size, lr=lr, temperature=temperature,
                       max_q_len=max_q_len, max_m_len=max_m_len, shared=shared, seed=seed, **enc_kw)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- training ----------
    def fit(self, train_df, mis_df, val_df=None):
        hp = self.hp
        random.seed(hp["seed"]); np.random.seed(hp["seed"]); torch.manual_seed(hp["seed"])
        self.mis_ids = mis_df["MisconceptionId"].to_numpy()
        self.mis_names = mis_df["MisconceptionName"].tolist()
        self.vocab = Vocab(list(train_df["query_text"]) + self.mis_names)
        enc_kw = {k: v for k, v in hp.items() if k in ("emb_dim", "hidden", "out_dim", "dropout")}
        self.model = DualEncoder(len(self.vocab), shared=hp["shared"], **enc_kw).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=hp["lr"])

        pairs = list(zip(train_df["query_text"], train_df["MisconceptionName"], train_df["MisconceptionId"]))
        for ep in range(hp["epochs"]):
            self.model.train()
            random.shuffle(pairs)
            total, n = 0.0, 0
            for batch in self._no_dup_batches(pairs, hp["batch_size"]):
                q_ids, q_mask = _pad([self.vocab.encode(q, hp["max_q_len"]) for q, _, _ in batch])
                m_ids, m_mask = _pad([self.vocab.encode(m, hp["max_m_len"]) for _, m, _ in batch])
                q = self.model.q_enc(q_ids.to(self.device), q_mask.to(self.device))
                m = self.model.m_enc(m_ids.to(self.device), m_mask.to(self.device))
                logits = q @ m.T / hp["temperature"]
                labels = torch.arange(len(batch), device=self.device)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item(); n += 1
            msg = f"[BiLSTM] epoch {ep + 1}/{hp['epochs']} loss={total / max(n, 1):.4f}"
            if val_df is not None:
                from src.evaluation.metrics import map_at_k
                ids, _ = self.predict_topk(val_df["query_text"].tolist(), k=3)
                msg += f" val MAP@3={map_at_k(val_df['MisconceptionId'], ids, 3):.4f}"
            print(msg)
        self._cache_mis_emb()
        return self

    @staticmethod
    def _no_dup_batches(pairs, bs):
        """Batch tanpa miskonsepsi ganda (kalau ganda, jadi false negative)."""
        remaining = list(pairs)
        while remaining:
            batch, used, rest = [], set(), []
            for p in remaining:
                if len(batch) < bs and p[2] not in used:
                    batch.append(p); used.add(p[2])
                else:
                    rest.append(p)
            if len(batch) <= 1:   # sisa hanya satu jenis miskonsepsi
                break
            yield batch
            remaining = rest

    # ---------- inference ----------
    @torch.no_grad()
    def _encode(self, texts, enc, max_len, bs=256):
        self.model.eval()
        outs = []
        for i in range(0, len(texts), bs):
            ids, mask = _pad([self.vocab.encode(t, max_len) for t in texts[i:i + bs]])
            outs.append(enc(ids.to(self.device), mask.to(self.device)).cpu())
        return torch.cat(outs)

    def _cache_mis_emb(self):
        self.mis_emb = self._encode(self.mis_names, self.model.m_enc, self.hp["max_m_len"])

    def predict_topk(self, queries, k=25):
        if getattr(self, "mis_emb", None) is None:
            self._cache_mis_emb()
        q = self._encode(list(queries), self.model.q_enc, self.hp["max_q_len"])
        sc, idx = (q @ self.mis_emb.T).topk(k, dim=1)
        return self.mis_ids[idx.numpy()].tolist(), sc.tolist()

    # ---------- simpan / muat ----------
    def save(self, path):
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "model.pt")
        (path / "vocab.json").write_text(json.dumps(self.vocab.itos))
        (path / "hparams.json").write_text(json.dumps(self.hp))

    @classmethod
    def load(cls, path, mis_df):
        path = Path(path)
        hp = json.loads((path / "hparams.json").read_text())
        obj = cls(**hp)
        obj.vocab = Vocab(); obj.vocab.itos = json.loads((path / "vocab.json").read_text())
        obj.vocab.stoi = {w: i for i, w in enumerate(obj.vocab.itos)}
        enc_kw = {k: v for k, v in hp.items() if k in ("emb_dim", "hidden", "out_dim", "dropout")}
        obj.model = DualEncoder(len(obj.vocab), shared=hp["shared"], **enc_kw).to(obj.device)
        obj.model.load_state_dict(torch.load(path / "model.pt", map_location=obj.device))
        obj.mis_ids = mis_df["MisconceptionId"].to_numpy()
        obj.mis_names = mis_df["MisconceptionName"].tolist()
        obj._cache_mis_emb()
        return obj
