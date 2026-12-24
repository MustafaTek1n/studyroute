"""
Adım 7 - Ders notu PDF'lerini indirme ve kontrol
=================================================
Proje dokümanındaki 12 PDF'i, dokümanda yazan TAM yollara indirir:
    docs/<konu>/<dosya>.pdf
Klasör adı = konu etiketi (sınıflandırıcının etiketleriyle aynı). Adım 8'de ChromaDB'ye
bu klasör adı "topic" metadata'sı olarak yazılacak.

Her dosya için kontrol:
  - Gerçekten PDF mi (ilk baytlar "%PDF")?
  - Sayfa sayısı
  - Metin katmanı var mı? (RAG için metin çıkarılabilmeli; taranmış sayfa = metin yok)

Çalıştırma:
    python download_docs.py            # eksik olanları indirir, hepsini kontrol eder
    python download_docs.py --force    # hepsini yeniden indirir

Bir dosya inmezse (site engellerse), script linki yazar: tarayıcıdan indirip
aynı yola elle kaydedin ve scripti tekrar çalıştırın (sadece kontrol yapar).
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
REPORT = ROOT / "results" / "step7_docs_report.txt"

# (kaydedilecek yol, link, dokümandaki açıklama)
SOURCES = [
    ("deep_learning/mit_deep_learning_lec1.pdf",
     "https://ocw.mit.edu/courses/6-7960-deep-learning-fall-2024/mit6_7960_f24_lec1.pdf",
     "MIT 6.7960 - Introduction to Deep Learning"),
    ("deep_learning/cs229_deep_learning.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes-deep_learning.pdf",
     "Stanford CS229 - Deep Learning"),
    ("deep_learning/backprop.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes-backprop.pdf",
     "Stanford CS229 - Backpropagation"),
    ("machine_learning/cs229_notes1.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes1.pdf",
     "Stanford CS229 - Linear and Logistic Regression"),
    ("machine_learning/cs229_notes2.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes2.pdf",
     "Stanford CS229 - Generative Learning"),
    ("machine_learning/cs229_notes3.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes3.pdf",
     "Stanford CS229 - Support Vector Machines"),
    ("machine_learning/cs229_notes7a.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes7a.pdf",
     "Stanford CS229 - k-Means"),
    ("machine_learning/cs229_notes10.pdf",
     "https://cs229.stanford.edu/notes-spring2019/cs229-notes10.pdf",
     "Stanford CS229 - Principal Component Analysis"),
    ("optimization/cs229_cvxopt.pdf",
     "https://cs229.stanford.edu/section/cs229-cvxopt.pdf",
     "Stanford CS229 - Convex Optimization Overview"),
    ("optimization/cs229_notes4.pdf",
     "https://cs229.stanford.edu/notes_archive/cs229-notes-all/cs229-notes4.pdf",
     "Stanford CS229 - Learning Theory"),
    ("search_algorithms/mit_ai_search.pdf",
     "https://www.ocw.mit.edu/courses/6-825-techniques-in-artificial-intelligence-sma-5504-fall-2002/"
     "66ac2a9beea4e159bbf040d1d5b9a113_Lecture2Final.pdf",
     "MIT 6.825 - Problem Solving and Search"),
    ("nlp/cs224n_notes.pdf",
     "https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf",
     "Stanford CS224N - Word Vectors"),
]

# Bazı siteler tarayıcı olmayan istekleri reddeder; sıradan bir tarayıcı gibi görünüyoruz.
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
MIN_CHARS_PER_PAGE = 100  # bunun altındaki sayfalar "metinsiz" sayılır (kapak, şekil, taranmış sayfa)


def is_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF-"):
        raise ValueError("inen dosya PDF değil (site bir HTML sayfası döndürmüş olabilir)")
    dest.write_bytes(data)


def inspect(path: Path) -> dict:
    """Sayfa sayısı, toplam karakter, metinsiz sayfalar ve ilk satır."""
    import pymupdf

    with pymupdf.open(path) as doc:
        texts = [page.get_text("text") for page in doc]
    chars = [len(t.strip()) for t in texts]
    first_line = next((ln.strip() for t in texts for ln in t.splitlines() if len(ln.strip()) > 15), "")
    return {
        "pages": len(texts),
        "chars": sum(chars),
        "empty_pages": [i + 1 for i, c in enumerate(chars) if c < MIN_CHARS_PER_PAGE],
        "first_line": first_line[:70],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Ders notu PDF'lerini indir ve kontrol et")
    ap.add_argument("--force", action="store_true", help="var olan dosyaları da yeniden indir")
    args = ap.parse_args()

    lines, failed = [], []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("--- İndirme ---")
    for rel, url, title in SOURCES:
        dest = DOCS / rel
        if dest.exists() and is_pdf(dest) and not args.force:
            log(f"[var]     {rel}")
            continue
        try:
            download(url, dest)
            log(f"[indi]    {rel}  ({dest.stat().st_size / 1024:.0f} KB)")
        except Exception as e:  # ağ hatası, 403, HTML sayfası...
            failed.append((rel, url))
            log(f"[HATA]    {rel}: {e}")

    log("\n--- Kontrol ---")
    log(f"{'Konu':<18} {'Dosya':<28} {'Sayfa':>5} {'Karakter':>9} {'Metinsiz sayfa':<16} İlk satır")
    totals = {}
    problems = []
    for rel, url, title in SOURCES:
        dest = DOCS / rel
        topic, name = rel.split("/")
        if not (dest.exists() and is_pdf(dest)):
            log(f"{topic:<18} {name:<28} {'-':>5} {'-':>9} {'YOK':<16}")
            problems.append(f"{rel} eksik")
            continue
        info = inspect(dest)
        empty = ",".join(map(str, info["empty_pages"])) or "-"
        if len(empty) > 15:
            empty = f"{len(info['empty_pages'])} sayfa"
        log(f"{topic:<18} {name:<28} {info['pages']:>5} {info['chars']:>9,} {empty:<16} {info['first_line']}")
        t = totals.setdefault(topic, {"files": 0, "pages": 0, "chars": 0})
        t["files"] += 1
        t["pages"] += info["pages"]
        t["chars"] += info["chars"]
        if info["chars"] < MIN_CHARS_PER_PAGE * info["pages"] / 2:
            problems.append(f"{rel}: metin katmanı zayıf/yok (taranmış PDF olabilir)")

    log("\n--- Konu bazında toplam ---")
    for topic in sorted(totals):
        t = totals[topic]
        log(f"{topic:<18} {t['files']} dosya  {t['pages']:>4} sayfa  {t['chars']:>9,} karakter")
    log(f"{'TOPLAM':<18} {sum(t['files'] for t in totals.values())} dosya  "
        f"{sum(t['pages'] for t in totals.values()):>4} sayfa  "
        f"{sum(t['chars'] for t in totals.values()):>9,} karakter")

    log("\n--- SONUÇ ---")
    if failed:
        log("İnmeyen dosyalar: tarayıcıdan indirip aşağıdaki yola kaydedin, sonra scripti tekrar çalıştırın.")
        for rel, url in failed:
            log(f"  docs/{rel}\n     {url}")
    if problems:
        for p in problems:
            log(f"  - {p}")
    else:
        log("12 PDF'in hepsi yerinde ve metin katmanı var.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
