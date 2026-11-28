"""Jalankan seluruh eksperimen & simpan tabel hasil.

Contoh:
    python -m src.run_experiments --models tfidf_sim tfidf_ridge
    python -m src.run_experiments --models bilstm sbert_pre sbert_ft rerank   # butuh GPU (Colab)
    python -m src.run_experiments --models tfidf_sim --no-meta                # ablation tanpa Subject/Construct

Output:
    results/results.csv          — metrik keseluruhan + seen/unseen per model
    results/per_subject_<m>.csv  — MAP@3 per topik
    results/predictions_<m>.csv  — top-25 prediksi tiap distraktor validasi (untuk analisis error)
"""
import argparse
import time

import pandas as pd

from src import config
from src.data.preprocess import load_raw
from src.data.text_utils import build_query_text
from src.evaluation.metrics import evaluate, map_at_k

ALL_MODELS = ["tfidf_sim", "tfidf_ridge", "tfidf_logreg", "bilstm", "sbert_pre", "sbert_ft", "rerank"]


def rebuild_queries(df, use_meta):
    df = df.copy()
    df["query_text"] = [build_query_text(r.SubjectName, r.ConstructName, r.QuestionText,
                                         r.CorrectText, r.WrongText, use_meta=use_meta)
                        for r in df.itertuples()]
    return df


def build_model(key, tr, mis, va, cache):
    if key == "tfidf_sim":
        from src.models.baseline_tfidf import TfidfSimilarity
        return TfidfSimilarity().fit(tr, mis), config.TFIDF_SIM_DIR
    if key in ("tfidf_ridge", "tfidf_logreg"):
        from src.models.baseline_tfidf import TfidfClassifier
        return TfidfClassifier(clf=key.split("_")[1]).fit(tr, mis), config.TFIDF_CLF_DIR
    if key == "bilstm":
        from src.models.bilstm_dual_encoder import BiLSTMDualEncoder
        return BiLSTMDualEncoder().fit(tr, mis, val_df=va), config.BILSTM_DIR
    if key == "sbert_pre":
        from src.models.sbert_biencoder import SBERTBiEncoder
        return SBERTBiEncoder().fit(tr, mis, do_train=False), None
    if key == "sbert_ft":
        from src.models.sbert_biencoder import SBERTBiEncoder
        m = SBERTBiEncoder(finetuned=True).fit(tr, mis)
        cache["sbert_ft"] = m
        return m, config.SBERT_FT_DIR
    if key == "rerank":
        from src.models.cross_encoder_reranker import CrossEncoderReranker
        from src.models.sbert_biencoder import SBERTBiEncoder
        retr = cache.get("sbert_ft")
        if retr is None:
            retr = (SBERTBiEncoder.load(config.SBERT_FT_DIR, mis) if config.SBERT_FT_DIR.exists()
                    else SBERTBiEncoder(finetuned=True).fit(tr, mis))
        return CrossEncoderReranker(retriever=retr).fit(tr, mis), config.CROSS_FT_DIR
    raise ValueError(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tfidf_sim", "tfidf_ridge"], choices=ALL_MODELS)
    ap.add_argument("--no-meta", action="store_true", help="ablation: tanpa Subject & Construct")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if not config.LONG_TRAIN.exists():
        raise SystemExit("Jalankan dulu: python -m src.data.preprocess")
    _, mis = load_raw()
    tr = pd.read_csv(config.LONG_TRAIN)
    va = pd.read_csv(config.LONG_VAL)
    if args.no_meta:
        tr, va = rebuild_queries(tr, False), rebuild_queries(va, False)
    tag = "_nometa" if args.no_meta else ""

    config.RESULTS_DIR.mkdir(exist_ok=True)
    res_path = config.RESULTS_DIR / "results.csv"
    results = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame()
    cache = {}

    for key in args.models:
        print(f"\n===== {key}{tag} =====")
        t0 = time.time()
        model, out_dir = build_model(key, tr, mis, va, cache)
        train_s = time.time() - t0
        ids, scores = model.predict_topk(va["query_text"].tolist(), k=max(config.EVAL_KS))
        y = va["MisconceptionId"].tolist()

        row = {"model": model.name + tag, "key": key + tag, "train_seconds": round(train_s, 1)}
        row.update(evaluate(y, ids, config.EVAL_KS))
        seen = va["is_seen"].to_numpy()
        row["MAP@3_seen"] = map_at_k([t for t, s in zip(y, seen) if s], [p for p, s in zip(ids, seen) if s], 3)
        row["MAP@3_unseen"] = map_at_k([t for t, s in zip(y, seen) if not s], [p for p, s in zip(ids, seen) if not s], 3)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

        # analisis per topik
        tmp = va[["QuestionId", "Letter", "SubjectName", "MisconceptionId", "MisconceptionName"]].copy()
        tmp["pred_top25"] = [" ".join(map(str, p)) for p in ids]
        tmp["AP@3"] = [map_at_k([t], [p], 3) for t, p in zip(y, ids)]
        tmp.to_csv(config.RESULTS_DIR / f"predictions_{key}{tag}.csv", index=False)
        (tmp.groupby("SubjectName")["AP@3"].agg(["mean", "count"])
            .rename(columns={"mean": "MAP@3", "count": "n"})
            .sort_values("n", ascending=False)
            .to_csv(config.RESULTS_DIR / f"per_subject_{key}{tag}.csv"))

        if not results.empty and "key" in results:
            results = results[results["key"] != row["key"]]
        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
        results.to_csv(res_path, index=False)

        if out_dir is not None and not args.no_save and not args.no_meta:
            model.save(out_dir)
            print(f"model disimpan di {out_dir}")

    print("\n===== RINGKASAN =====")
    cols = ["model", "MAP@1", "MAP@3", "MAP@25", "Recall@3", "Recall@25", "MAP@3_seen", "MAP@3_unseen"]
    print(results[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
