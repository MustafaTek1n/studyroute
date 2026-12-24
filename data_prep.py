"""
Adım 1 - Veri inceleme ve hazırlama
====================================
Ne yapar?
  1. Ham CSV'yi (data/raw/ai_konu_dataset.csv) okur.
  2. Sütun adlarını proje dokümanındaki adlara çevirir: metin -> question, konu -> topic.
  3. Türkçe konu etiketlerini docs/ altındaki klasör adlarıyla aynı İngilizce etiketlere çevirir.
     (Doküman: "sınıflandırma ve doküman metadata'sında aynı etiketleri kullanın.")
  4. Veri kalitesini kontrol eder (boş satır, kopya, etiket çakışması).
  5. Her soruya bir group_id verir: aynı kavramı soran yakın kopyalar
     ("X nedir?", "X nedir? Açıkla.", "X nasıl çalışır?") aynı gruba düşer.
     Böylece Adım 3'teki fold'larda bu kopyalar hep aynı tarafta kalır (veri sızıntısı olmaz).
  6. Çıktılar:
       data/ai_topic_dataset.csv     -> question, topic, group_id  (sonraki adımların kullanacağı dosya)
       results/step1_data_report.txt -> kontrol sonuçlarının özeti

Çalıştırma (proje klasöründe):
    python data_prep.py
"""
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "ai_konu_dataset.csv"
OUT_CSV = ROOT / "data" / "ai_topic_dataset.csv"
REPORT = ROOT / "results" / "step1_data_report.txt"

# Türkçe etiket -> docs/ klasör adı (dokümandaki yollar İngilizce olduğu için)
LABEL_MAP = {
    "derin_ogrenme": "deep_learning",
    "makine_ogrenmesi": "machine_learning",
    "optimizasyon": "optimization",
    "arama_algoritmalari": "search_algorithms",
    "nlp": "nlp",
}

# Soru kalıbının sonundaki soru ifadeleri: bunlar atılınca geriye "kavram" kalır.
# Örnek: "AdaGrad nasıl çalışır?" -> "adagrad",  "AdaGrad nedir? Açıkla." -> "adagrad"
QUESTION_TAIL = re.compile(
    r"\s+(nedir|nelerdir|nasıl \w+|neden \w+|ne işe yarar|ne zaman \w+|ne \w+)$"
)


def normalize(text: str) -> str:
    """Küçük harf, 'Açıkla' ekini ve noktalamayı at, boşlukları sadeleştir."""
    s = text.lower().strip()
    s = re.sub(r"\baçıkla\b", " ", s)  # "Explain" eşdeğeri
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def concept_key(text: str) -> str:
    """Sorunun sorduğu kavram: normalize edilmiş metinden soru kalıbı atılır."""
    return QUESTION_TAIL.sub("", normalize(text))


def main() -> None:
    lines = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    df = pd.read_csv(RAW_CSV, encoding="utf-8")
    log(f"Ham dosya: {RAW_CSV.name}  |  satır: {len(df)}  |  sütunlar: {list(df.columns)}")

    # 1) Sütun adları ve etiketler
    df = df.rename(columns={"metin": "question", "konu": "topic"})
    unknown = set(df["topic"]) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Bilinmeyen etiket(ler): {unknown}")
    df["topic"] = df["topic"].map(LABEL_MAP)
    df["question"] = df["question"].astype(str).str.strip()

    # 2) Temel kontroller
    log("\n--- Temel kontroller ---")
    log(f"Boş hücre sayısı: {int(df.isna().sum().sum())}")
    log("Konu dağılımı:")
    for t, c in df["topic"].value_counts().sort_index().items():
        log(f"  {t:<18} {c}")
    words = df["question"].str.split().str.len()
    log(f"Soru uzunluğu (kelime): ort={words.mean():.2f}, min={words.min()}, max={words.max()}")

    # 3) Kopyalar
    log("\n--- Kopya kontrolü ---")
    exact_dup_rows = int(df["question"].duplicated().sum())
    log(f"Birebir aynı metne sahip fazladan satır: {exact_dup_rows}")

    conflicts = (
        df[df["question"].duplicated(keep=False)]
        .groupby("question")["topic"]
        .agg(lambda s: sorted(set(s)))
    )
    conflicts = conflicts[conflicts.str.len() > 1]
    log(f"Aynı metin ama FARKLI etiket (çakışan soru): {len(conflicts)}")
    for q, topics in conflicts.items():
        log(f"  - {q}  ->  {', '.join(topics)}")

    df["norm"] = df["question"].map(normalize)
    df["concept"] = df["question"].map(concept_key)
    explain_rows = int(df["question"].str.contains(r"\bAçıkla\b").sum())
    log(f"'Açıkla' ekli soru sayısı: {explain_rows}")
    log(f"Normalize sonrası farklı soru sayısı: {df['norm'].nunique()}")
    log(f"Farklı kavram (grup) sayısı: {df['concept'].nunique()}")

    group_sizes = df.groupby("concept").size()
    log("Grup büyüklükleri:")
    for size, n in group_sizes.value_counts().sort_index().items():
        log(f"  {size} soruluk grup: {n}")

    cross = df.groupby("concept")["topic"].nunique()
    log(f"Birden fazla konuya etiketlenmiş kavram: {int((cross > 1).sum())}")

    # 4) group_id ata ve kaydet
    df["group_id"] = df["concept"].astype("category").cat.codes
    out = df[["question", "topic", "group_id"]]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")
    log(f"\nKaydedildi: {OUT_CSV.relative_to(ROOT)}  ({len(out)} satır)")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
