"""
Adım 4 - Bağımsız test setinin kontrolü
========================================
data/test_set.csv dosyasının dokümandaki şartlara uyduğunu kontrol eder:
  - Sütunlar question, topic; 5 konu; her konuda en az 50 soru (toplam >= 250)
  - Etiketler eğitim verisindeki etiketlerle aynı
  - Test içinde kopya yok
  - Eğitim verisiyle (ai_topic_dataset.csv):
      1. Birebir aynı soru yok
      2. "Açıkla"/noktalama/büyük-küçük harf farkı dışında aynı soru yok
      3. Aynı kavramı soran soru yok ("X nedir?" <-> "X nasıl çalışır?")
      4. Yakın paraphrase yok: her test sorusunun eğitimdeki EN BENZER sorusu bulunur
         - karakter TF-IDF kosinüs benzerliği  (yazım benzerliği)
         - Sentence-BERT kosinüs benzerliği    (anlam benzerliği)
         Eşiği aşan çiftler elle incelenmek üzere listelenir.

BU SCRIPT HİÇBİR MODELİ TEST SETİNDE ÇALIŞTIRMAZ; sadece soruları karşılaştırır.

Çalıştırma:
    python step4_check_test_set.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_prep import concept_key, normalize
from features import SBERTFeaturizer, clean_join

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data" / "ai_topic_dataset.csv"
TEST = ROOT / "data" / "test_set.csv"
REPORT = ROOT / "results" / "step4_test_set_check.txt"

MIN_PER_TOPIC = 50
CHAR_THRESHOLD = 0.80   # karakter benzerliği bunun üstündeyse incelenir
SBERT_THRESHOLD = 0.90  # anlam benzerliği bunun üstündeyse incelenir


def main() -> None:
    lines, problems = [], []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    train = pd.read_csv(TRAIN, encoding="utf-8")
    test = pd.read_csv(TEST, encoding="utf-8")
    test["question"] = test["question"].str.strip()

    # 1) Yapı
    log("--- Yapı ---")
    log(f"Sütunlar: {list(test.columns)}")
    if list(test.columns) != ["question", "topic"]:
        problems.append("Sütunlar 'question, topic' olmalı")
    counts = test["topic"].value_counts().sort_index()
    for t, c in counts.items():
        log(f"  {t:<18} {c}")
    log(f"Toplam: {len(test)}")
    unknown = set(test["topic"]) - set(train["topic"])
    if unknown:
        problems.append(f"Eğitimde olmayan etiket: {unknown}")
    if (counts < MIN_PER_TOPIC).any() or len(counts) != train["topic"].nunique():
        problems.append(f"Her konuda en az {MIN_PER_TOPIC} soru olmalı")
    if test["question"].isna().any():
        problems.append("Boş soru var")

    # 2) Test içi kopyalar
    log("\n--- Test seti içinde kopya ---")
    t_norm = test["question"].map(normalize)
    t_conc = test["question"].map(concept_key)
    dup_q = int(t_norm.duplicated().sum())
    dup_c = int(t_conc.duplicated().sum())
    log(f"Aynı soru: {dup_q} | aynı kavram: {dup_c}")
    if dup_q or dup_c:
        problems.append("Test seti içinde tekrar eden soru/kavram var")
        log(test[t_conc.duplicated(keep=False)].to_string())

    # 3) Eğitimle birebir / normalize / kavram çakışması
    log("\n--- Eğitim verisiyle çakışma ---")
    tr_exact = set(train["question"].str.strip())
    tr_norm = set(train["question"].map(normalize))
    tr_conc = set(train["question"].map(concept_key))
    exact = test[test["question"].isin(tr_exact)]
    norm = test[t_norm.isin(tr_norm)]
    conc = test[t_conc.isin(tr_conc)]
    log(f"Birebir aynı: {len(exact)} | normalize sonrası aynı: {len(norm)} | aynı kavram: {len(conc)}")
    for name, part in [("birebir", exact), ("normalize", norm), ("kavram", conc)]:
        if len(part):
            problems.append(f"Eğitimle {name} çakışma: {len(part)} soru")
            log(part.to_string())

    # 4) Yakın paraphrase: en benzer eğitim sorusu
    log("\n--- En benzer eğitim sorusu (yakın paraphrase kontrolü) ---")
    char = TfidfVectorizer(preprocessor=clean_join, analyzer="char_wb", ngram_range=(3, 5))
    char.fit(pd.concat([train["question"], test["question"]]))
    sim_c = cosine_similarity(char.transform(test["question"]), char.transform(train["question"]))

    sbert = SBERTFeaturizer()
    sim_s = sbert.transform(test["question"]) @ sbert.transform(train["question"]).T  # vektörler normalize

    test["char_sim"] = sim_c.max(axis=1)
    test["char_nn"] = train["question"].to_numpy()[sim_c.argmax(axis=1)]
    test["sbert_sim"] = sim_s.max(axis=1)
    test["sbert_nn"] = train["question"].to_numpy()[sim_s.argmax(axis=1)]

    log(f"Karakter benzerliği : ort {test.char_sim.mean():.2f} | en yüksek {test.char_sim.max():.2f}")
    log(f"SBERT benzerliği    : ort {test.sbert_sim.mean():.2f} | en yüksek {test.sbert_sim.max():.2f}")

    flagged = test[(test.char_sim >= CHAR_THRESHOLD) | (test.sbert_sim >= SBERT_THRESHOLD)]
    log(f"Eşiği aşan (karakter >= {CHAR_THRESHOLD} veya SBERT >= {SBERT_THRESHOLD}): {len(flagged)}")
    for r in flagged.itertuples():
        log(f"  [{r.topic}] {r.question}")
        log(f"      karakter {r.char_sim:.2f} -> {r.char_nn}")
        log(f"      SBERT    {r.sbert_sim:.2f} -> {r.sbert_nn}")

    log("\nEn benzer 10 çift (SBERT):")
    for r in test.nlargest(10, "sbert_sim").itertuples():
        log(f"  {r.sbert_sim:.2f}  {r.question}  <->  {r.sbert_nn}")

    test.to_csv(ROOT / "results" / "step4_test_similarity.csv", index=False, encoding="utf-8")

    log("\n--- SONUÇ ---")
    if problems:
        log("SORUN VAR:")
        for p in problems:
            log(f"  - {p}")
    else:
        log("Zorunlu kontrollerin hepsi geçti.")
    if len(flagged):
        log(f"{len(flagged)} soru eşiği aştı: yukarıdaki listeyi elle inceleyin "
            f"(aynı kavram mı, yoksa sadece kalıp benzerliği mi?).")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
