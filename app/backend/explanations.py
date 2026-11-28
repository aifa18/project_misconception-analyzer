"""Pembuat "kartu penjelasan" (materi koreksi) untuk setiap diagnosis.

Dataset Eedi tidak menyediakan materi koreksi, jadi kartu dibuat dari:
  - deskripsi miskonsepsi hasil prediksi model
  - ConstructName soal (konsep yang seharusnya dikuasai)
  - jawaban benar soal
Kartu buatan manual (Bahasa Indonesia) bisa ditambahkan di
data/explanations_id.json dengan format:
  {"<MisconceptionId>": {"judul": "...", "penjelasan": "...", "tips": "..."}}
dan akan dipakai menggantikan template otomatis.
"""
import json
import re

from src import config

CUSTOM_PATH = config.ROOT / "data" / "explanations_id.json"
_custom = json.loads(CUSTOM_PATH.read_text(encoding="utf-8")) if CUSTOM_PATH.exists() else {}

_THINKS = re.compile(r"^(Thinks|Believes|Assumes)\b", re.I)
_DOESNT = re.compile(r"^(Does not|Doesn't|Unable to|Fails to|Cannot)\b", re.I)
_CONFUSE = re.compile(r"\b(Confuses|Mixes up)\b", re.I)


def _kategori(name: str) -> str:
    if _CONFUSE.search(name):
        return "Konsep tertukar"
    if _THINKS.search(name):
        return "Asumsi keliru"
    if _DOESNT.search(name):
        return "Pemahaman belum lengkap"
    return "Kesalahan prosedur"


def build_card(misconception_id: int, misconception_name: str, question: dict, letter: str) -> dict:
    correct = question["CorrectAnswer"]
    base = {
        "kategori": _kategori(misconception_name),
        "judul": misconception_name,
        "pesan": f"Kamu memilih opsi {letter} — kemungkinan kamu: \"{misconception_name}\"",
        "konsep_yang_diuji": question["ConstructName"],
        "jawaban_benar": f"{correct}: {question[f'Answer{correct}Text']}",
        "tips": ("Coba kerjakan ulang langkah demi langkah dengan fokus pada konsep: "
                 f"{question['ConstructName']}. Bandingkan langkahmu dengan jawaban benar "
                 "dan cari di langkah mana perbedaannya muncul."),
    }
    custom = _custom.get(str(misconception_id))
    if custom:
        base.update({k: v for k, v in custom.items() if v})
    return base
