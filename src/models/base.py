"""Antarmuka bersama semua model.

Setiap model menerima daftar teks query (soal + opsi salah) dan mengembalikan
top-k MisconceptionId beserta skornya, sehingga evaluasi & aplikasi bisa
memakai model apa pun secara seragam.
"""
from abc import ABC, abstractmethod
from typing import List, Tuple

import pandas as pd


class MisconceptionRanker(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, mis_df: pd.DataFrame) -> "MisconceptionRanker":
        """train_df wajib punya kolom: query_text, MisconceptionId, MisconceptionName."""

    @abstractmethod
    def predict_topk(self, queries: List[str], k: int = 25) -> Tuple[List[List[int]], List[List[float]]]:
        """Return (ids, scores), masing-masing berbentuk [n_query][k]."""

    def save(self, path):
        raise NotImplementedError

    @classmethod
    def load(cls, path, mis_df: pd.DataFrame):
        raise NotImplementedError
