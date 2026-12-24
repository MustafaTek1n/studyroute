"""
Adım 2 - Temsil kontrolü
=========================
Üç temsilin doğru çalıştığını kontrol eder. MODEL EĞİTMEZ (o Adım 3).

Yaptığı şey:
  1. Veriyi grup bazlı 80/20 böler (yakın kopyalar aynı tarafta kalır).
  2. Her temsili SADECE %80'lik kısma fit eder, iki kısmı da vektöre çevirir.
  3. Boyut, seyreklik, süre ve (Word2Vec için) görülmemiş kelime oranını yazar.
  4. Basit bir anlamlılık testi: doğrulama kısmındaki her soru için eğitim kısmındaki
     en benzer soruyu (kosinüs benzerliği) bulur ve konusu aynı mı diye bakar.
     Bu bir sınıflandırıcı değil, "vektörler anlam taşıyor mu?" kontrolü.
  5. Birkaç örnek soru için en benzer 3 eğitim sorusunu gösterir.

Çalıştırma:
    python step2_features_demo.py
İlk çalıştırmada Sentence-BERT modeli (~470 MB) internetten indirilir.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

from features import REPRESENTATIONS, Word2VecFeaturizer, get_featurizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ai_topic_dataset.csv"
REPORT = ROOT / "results" / "step2_features_report.txt"

# Veri setinde OLMAYAN, yeni yazılmış örnek sorular
EXAMPLES = [
    "Dijkstra algoritması nasıl çalışır?",
    "Self-attention ne işe yarar?",
    "Word embedding nedir?",
]


def main() -> None:
    lines = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    df = pd.read_csv(DATA, encoding="utf-8")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(splitter.split(df, df["topic"], groups=df["group_id"]))
    tr, va = df.iloc[tr_idx], df.iloc[va_idx]
    shared = set(tr["group_id"]) & set(va["group_id"])
    log(f"Eğitim: {len(tr)} soru | Doğrulama: {len(va)} soru | ortak grup: {len(shared)}")

    summary = []
    for name in REPRESENTATIONS:
        log(f"\n=== {name.upper()} ===")
        feat = get_featurizer(name)
        t0 = time.perf_counter()
        feat.fit(tr["question"].tolist())
        Xtr = feat.transform(tr["question"].tolist())
        Xva = feat.transform(va["question"].tolist())
        secs = time.perf_counter() - t0

        dense = not hasattr(Xtr, "nnz")
        nonzero = (np.count_nonzero(Xtr) if dense else Xtr.nnz) / (Xtr.shape[0] * Xtr.shape[1])
        log(f"Boyut: {Xtr.shape[1]} | tür: {'yoğun (dense)' if dense else 'seyrek (sparse)'} "
            f"| dolu hücre oranı: %{100 * nonzero:.2f} | süre: {secs:.1f} sn")

        if isinstance(feat, Word2VecFeaturizer):
            log(f"Sözlük: {len(feat.model_.wv)} kelime | doğrulamada görülmemiş kelime oranı: "
                f"%{100 * feat.oov_rate(va['question']):.1f}")
            zero_rows = int((np.abs(Xva).sum(axis=1) == 0).sum())
            log(f"Hiç bilinen kelimesi olmayan (sıfır vektör) doğrulama sorusu: {zero_rows}")

        sims = cosine_similarity(Xva, Xtr)
        nn = sims.argmax(axis=1)
        agree = (tr["topic"].values[nn] == va["topic"].values).mean()
        log(f"Anlamlılık testi - en benzer eğitim sorusu aynı konuda: %{100 * agree:.1f}")
        summary.append((name, Xtr.shape[1], secs, agree))

        Xex = feat.transform(EXAMPLES)
        ex_sims = cosine_similarity(Xex, Xtr)
        for q, row in zip(EXAMPLES, ex_sims):
            log(f"  '{q}' için en benzer 3 eğitim sorusu:")
            for j in row.argsort()[::-1][:3]:
                log(f"     {row[j]:.2f}  {tr['question'].iloc[j]}  [{tr['topic'].iloc[j]}]")

    log("\n=== ÖZET ===")
    log(f"{'Temsil':<8} {'Boyut':>7} {'Süre(sn)':>9} {'En yakın komşu aynı konu':>26}")
    for name, dim, secs, agree in summary:
        log(f"{name:<8} {dim:>7} {secs:>9.1f} {'%' + format(100 * agree, '.1f'):>26}")
    log("(Şans seviyesi 5 konu için %20'dir.)")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
