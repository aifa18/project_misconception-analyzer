"""Backend API Diagnostic Quiz Portal (FastAPI).

Jalankan dari root proyek:
    uvicorn app.backend.main:app --reload
lalu buka http://127.0.0.1:8000

Pilih model lewat env var:  MODEL=tfidf | bilstm | sbert | rerank | auto (default)
"""
import random
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.backend.explanations import build_card
from src import config
from src.inference.predictor import MisconceptionPredictor

FRONTEND = config.ROOT / "app" / "frontend"

app = FastAPI(title="Multiple-Choice Distractor & Misconception Analyzer")
predictor = MisconceptionPredictor()
questions = pd.read_csv(config.QUESTIONS_WIDE)
# Kuis memakai soal split VALIDASI agar diagnosis tidak "menyontek" data latih.
quiz_pool = questions[questions["split"] == "val"].reset_index(drop=True)
q_by_id = {int(r["QuestionId"]): r.to_dict() for _, r in questions.iterrows()}


class AnswerIn(BaseModel):
    question_id: int
    letter: str
    top_k: int = 3


def _public(q: dict) -> dict:
    """Data soal yang dikirim ke frontend (tanpa kunci & label)."""
    return {
        "question_id": int(q["QuestionId"]),
        "subject": q["SubjectName"],
        "construct": q["ConstructName"],
        "text": q["QuestionText"],
        "options": {L: q[f"Answer{L}Text"] for L in "ABCD"},
    }


@app.get("/api/info")
def info():
    return {"model": predictor.model_name, "n_questions": len(quiz_pool),
            "n_misconceptions": len(predictor.mis)}


@app.get("/api/subjects")
def subjects():
    vc = quiz_pool["SubjectName"].value_counts()
    return [{"name": s, "count": int(c)} for s, c in vc.items()]


@app.get("/api/quiz")
def quiz(n: int = 5, subject: Optional[str] = None, seed: Optional[int] = None):
    pool = quiz_pool if not subject else quiz_pool[quiz_pool["SubjectName"] == subject]
    if pool.empty:
        raise HTTPException(404, "Topik tidak ditemukan")
    rng = random.Random(seed)
    idx = rng.sample(range(len(pool)), min(n, len(pool)))
    return [_public(pool.iloc[i].to_dict()) for i in idx]


@app.post("/api/answer")
def answer(body: AnswerIn):
    q = q_by_id.get(body.question_id)
    letter = body.letter.upper()
    if q is None or letter not in "ABCD":
        raise HTTPException(400, "question_id / letter tidak valid")
    correct = q["CorrectAnswer"]
    if letter == correct:
        return {"correct": True, "correct_letter": correct}

    preds = predictor.diagnose(q, letter, k=body.top_k)
    for p in preds:
        p["card"] = build_card(p["misconception_id"], p["name"], q, letter)

    label = q.get(f"Misconception{letter}Id")
    ground_truth = None
    if pd.notna(label):
        ground_truth = {"misconception_id": int(label),
                        "name": predictor.id2name.get(int(label)),
                        "rank_in_prediction": next((i + 1 for i, p in enumerate(preds)
                                                    if p["misconception_id"] == int(label)), None)}
    return {"correct": False, "correct_letter": correct,
            "correct_text": q[f"Answer{correct}Text"], "chosen": letter,
            "diagnosis": preds, "ground_truth": ground_truth, "model": predictor.model_name}


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
