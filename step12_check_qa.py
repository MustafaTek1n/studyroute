"""
Adım 12 - QA setinin kontrolü
==============================
data/qa_set.csv dosyasının proje dokümanındaki şartlara uyduğunu ve beklenen parçaların
(expected_chunk_id) geçerli olduğunu kontrol eder. LLM ya da arama ÇALIŞTIRMAZ.

Kontroller:
  1. Gerekli sütunlar var; en az 50 soru; her konuda en az 10 soru
  2. Her expected_chunk_id, data/chunks.csv içinde (yani ChromaDB indeksinde) var
  3. topic / source_pdf / page bilgileri o parçanınkiyle aynı
  4. "evidence" ifadesi beklenen parçanın metninde birebir geçiyor
     (referans cevabın dayandığı cümle gerçekten o parçada)
  5. Aynı evidence başka parçalarda da geçiyorsa listelenir (beklenen parça belirsiz olabilir)
  6. acceptable_chunk_ids: beklenen parça ile başlıyor ve hepsi indekste var
  7. Tekrar eden soru ya da aynı parçayı bekleyen birden fazla soru var mı

Çalıştırma:
    python step12_check_qa.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
QA = ROOT / "data" / "qa_set.csv"
CHUNKS = ROOT / "data" / "chunks.csv"
REPORT = ROOT / "results" / "step12_qa_check.txt"

REQUIRED = ["qa_id", "question", "topic", "expected_chunk_id", "source_pdf", "page",
            "reference_answer", "question_type", "evidence"]
MIN_TOTAL, MIN_PER_TOPIC = 50, 10


def main() -> None:
    lines, problems = [], []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    qa = pd.read_csv(QA, encoding="utf-8")
    chunks = pd.read_csv(CHUNKS, encoding="utf-8").set_index("chunk_id")
    chunks["text"] = chunks["text"].fillna("").astype(str)

    log("--- Yapı ---")
    missing = [c for c in REQUIRED if c not in qa.columns]
    if missing:
        problems.append(f"Eksik sütun: {missing}")
    log(f"Soru sayısı: {len(qa)}")
    counts = qa["topic"].value_counts().sort_index()
    for t, n in counts.items():
        log(f"  {t:<18} {n}")
    if len(qa) < MIN_TOTAL:
        problems.append(f"En az {MIN_TOTAL} soru olmalı")
    if (counts < MIN_PER_TOPIC).any() or len(counts) < 5:
        problems.append(f"Her konuda en az {MIN_PER_TOPIC} soru olmalı")
    log("Soru türleri: " + ", ".join(f"{k} {v}" for k, v in qa["question_type"].value_counts().items()))
    log("Kaynak PDF sayısı: " + str(qa["source_pdf"].nunique()))

    log("\n--- Beklenen parçalar ---")
    bad = 0
    for r in qa.itertuples():
        if r.expected_chunk_id not in chunks.index:
            problems.append(f"{r.qa_id}: {r.expected_chunk_id} indekste yok")
            bad += 1
            continue
        c = chunks.loc[r.expected_chunk_id]
        if (c["topic"], c["source"], int(c["page"])) != (r.topic, r.source_pdf, int(r.page)):
            problems.append(f"{r.qa_id}: topic/source/page uyuşmuyor")
            bad += 1
        acc = str(getattr(r, "acceptable_chunk_ids", r.expected_chunk_id)).split(";")
        if acc[0] != r.expected_chunk_id or any(a not in chunks.index for a in acc):
            problems.append(f"{r.qa_id}: acceptable_chunk_ids geçersiz")
            bad += 1
        if r.evidence not in c["text"]:
            problems.append(f"{r.qa_id}: evidence '{r.evidence}' beklenen parçada geçmiyor")
            bad += 1
    log(f"Geçerli olmayan satır: {bad}")

    log("\n--- Belirsizlik (evidence başka parçalarda da geçiyor mu?) ---")
    ambiguous = 0
    for r in qa.itertuples():
        others = [cid for cid, txt in chunks["text"].items()
                  if cid != r.expected_chunk_id and r.evidence in txt]
        if others:
            ambiguous += 1
            log(f"  {r.qa_id} '{r.evidence}' -> ayrıca: {', '.join(others[:4])}")
    log(f"Evidence'ı başka parçada da geçen soru: {ambiguous} "
        "(örtüşen parçalardan geliyorsa normal; içerik aynı olduğu için Adım 13'te not edilir)")

    log("\n--- Tekrarlar ---")
    dq = int(qa["question"].duplicated().sum())
    dc = qa[qa["expected_chunk_id"].duplicated(keep=False)]["expected_chunk_id"].unique().tolist()
    log(f"Tekrar eden soru: {dq} | birden fazla sorunun beklediği parça: {dc or 'yok'}")
    if dq:
        problems.append("Tekrar eden soru var")

    log("\n--- SONUÇ ---")
    if problems:
        log("SORUN VAR:")
        for p in problems:
            log(f"  - {p}")
    else:
        log(f"Tüm kontroller geçti: {len(qa)} soru, {qa['source_pdf'].nunique()} PDF, her beklenen parça geçerli.")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
