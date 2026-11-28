"""Exploratory Data Analysis — statistik & grafik untuk bab Dataset di paper.

Jalankan: python -m src.eda      (output di results/figures/ dan results/eda_summary.txt)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data.preprocess import load_raw, wide_to_long


def main():
    out = config.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    train, mis = load_raw()
    long_all = wide_to_long(train, mis, keep_unlabeled=True)
    labeled = long_all.dropna(subset=["MisconceptionId"])
    freq = labeled["MisconceptionId"].value_counts()

    n_img = int(train.QuestionText.str.contains(r"!\[", regex=True).sum())
    lines = [
        f"Jumlah soal                 : {len(train)}",
        f"Jumlah topik (Subject)      : {train.SubjectName.nunique()}",
        f"Jumlah konsep (Construct)   : {train.ConstructName.nunique()}",
        f"Total opsi pengecoh         : {len(long_all)}",
        f"Opsi pengecoh berlabel      : {len(labeled)} ({len(labeled) / len(long_all):.1%})",
        f"Miskonsepsi di katalog      : {len(mis)}",
        f"Miskonsepsi muncul di train : {freq.size}",
        f"Miskonsepsi muncul 1x       : {(freq == 1).sum()}",
        f"Miskonsepsi tidak pernah muncul: {len(mis) - freq.size}",
        f"Soal mengandung gambar      : {n_img}",
    ]
    (config.RESULTS_DIR / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 1. distribusi long-tail miskonsepsi
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(freq) + 1), freq.values)
    plt.yscale("log"); plt.xlabel("Peringkat miskonsepsi"); plt.ylabel("Frekuensi (log)")
    plt.title("Distribusi long-tail label miskonsepsi"); plt.tight_layout()
    plt.savefig(out / "longtail_misconceptions.png", dpi=150); plt.close()

    # 2. topik terbanyak
    top = train.SubjectName.value_counts().head(15)[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top.index, top.values)
    plt.xlabel("Jumlah soal"); plt.title("15 topik dengan soal terbanyak"); plt.tight_layout()
    plt.savefig(out / "top_subjects.png", dpi=150); plt.close()

    # 3. panjang teks query
    lens = labeled["query_text"].str.split().str.len()
    plt.figure(figsize=(8, 4)); plt.hist(lens, bins=50)
    plt.xlabel("Jumlah kata input"); plt.ylabel("Jumlah sampel")
    plt.title("Panjang teks input (soal + opsi salah)"); plt.tight_layout()
    plt.savefig(out / "query_length.png", dpi=150); plt.close()
    print(f"Grafik disimpan di {out}")


if __name__ == "__main__":
    main()
