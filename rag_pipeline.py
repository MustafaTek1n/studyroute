"""
rag_pipeline.py - Ders notlarını indeksler ve konu filtreli arama yapar
=======================================================================
Adım 8:
    python rag_pipeline.py index                       # docs/ altındaki PDF'leri parçalar, ChromaDB'ye yazar
    python rag_pipeline.py search "soru" --topic nlp   # konu filtreli arama (filtresiz: --topic yazmayın)
    python rag_pipeline.py stats                       # indeksin özeti

Akış:
    PDF -> sayfa metni (PyMuPDF) -> temizleme -> sayfa içinde parçalama (chunk)
        -> embedding (çok dilli multilingual-e5-small) -> ChromaDB (cosine)
Her parçanın metadata'sı (proje dokümanının istediği):
    topic     = klasör adı (sınıflandırıcı etiketiyle aynı)
    source    = PDF dosya adı
    page      = sayfa numarası (1'den başlar)
    chunk_id  = kararlı ID: <dosya>_p<sayfa>_c<sıra>   örn. backprop_p1_c0
Aynı ayarlarla her yeniden indekslemede aynı ID'ler üretilir (QA setindeki beklenen
chunk ID'leri bu yüzden geçerli kalır). Ayarlar değişirse ID'ler değişir: CHUNK_* sabitleri
Adım 12'den (QA seti) sonra DEĞİŞTİRİLMEMELİ.

Diğer modüller şunları kullanır:
    doc_search(query, topic=None, k=5)  -> sıralı parçalar (Proje 3'teki doc_search aracı)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
CHROMA_DIR = ROOT / "chroma_db"
CHUNKS_CSV = ROOT / "data" / "chunks.csv"
REPORT = ROOT / "results" / "step8_index_report.txt"
COLLECTION = "lecture_notes"

# ---- Parçalama ayarları (Adım 12'den sonra değiştirmeyin) ----
CHUNK_CHARS = 1000      # hedef parça uzunluğu (karakter); ~250 token, modelin 512 token sınırının altında
CHUNK_OVERLAP = 150     # ardışık parçalar arasındaki örtüşme (bir cümlenin iki parçaya bölünüp kaybolmaması için)
MIN_CHUNK_CHARS = 200   # bundan kısa son parça bir öncekiyle birleştirilir
MIN_PAGE_CHARS = 100    # bundan az metni olan sayfalar atlanır (kapak, yalnızca şekil)
# Slaytlarda aynı slayt adım adım açılır: her adım ayrı sayfadır ve bir öncekinin metnini tekrarlar.
# Kısa bir sayfanın kelimelerinin BUILD_CONTAINMENT kadarı bir sonraki sayfada da varsa sayfa
# "ara adım" sayılır ve atlanır; yalnızca en tam hali indekslenir.
# PDF'teki bazı şekiller metin yerine kontrol karakteri (\x00, \x01...) olarak çıkar.
# Parçalar oluşturulduktan SONRA bu karakterler silinir ve metninin çoğu harf olmayan
# parçalar atlanır. Numaralandırma filtrelemeden önce yapıldığı için diğer chunk ID'leri değişmez.
MIN_ALPHA_RATIO = 0.3
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
BUILD_MAX_CHARS = 800       # yalnızca kısa (slayt) sayfalara uygulanır; yoğun ders notu sayfaları etkilenmez
BUILD_CONTAINMENT = 0.9

# ---- Embedding modeli ----
# multilingual-e5-small: 100'den fazla dil, Türkçe soru <-> İngilizce metin eşleştirmesi için eğitilmiş,
# 512 token girdi (Adım 2'deki MiniLM'in sınırı 128 token: 1000 karakterlik parçayı keserdi).
# E5 ailesi metne ön ek ister: sorgular "query: ", belgeler "passage: ".
EMBED_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


# --------------------------------------------------------------------------
# 1) PDF -> temiz sayfa metni
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")                    # yumuşak tire
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # satır sonunda bölünmüş kelime: "optimi-\nzation"
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)           # satır sonları -> boşluk
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def page_texts(pdf: Path) -> list[tuple[int, str]]:
    """[(sayfa_no, temiz metin)]; sayfa metni bloklardan (paragraflar) birleştirilir."""
    import pymupdf

    out = []
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, start=1):
            blocks = page.get_text("blocks", sort=True)    # (x0, y0, x1, y1, metin, blok_no, tür)
            paras = [clean_text(b[4]) for b in blocks if b[6] == 0]   # tür 0 = metin bloğu
            text = "\n".join(p for p in paras if p)
            out.append((i, text))
    return out


# --------------------------------------------------------------------------
# 2) Sayfa içinde parçalama
# --------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?:;])\s+(?=[A-Z0-9(\[])")


def split_units(text: str) -> list[str]:
    """Metni paragraf ve cümlelere ayırır; çok uzun cümleler kelime sınırından bölünür."""
    units = []
    for para in text.split("\n"):
        for sent in _SENT_SPLIT.split(para):
            sent = sent.strip()
            while len(sent) > CHUNK_CHARS:
                cut = sent.rfind(" ", 0, CHUNK_CHARS)
                cut = cut if cut > CHUNK_CHARS // 2 else CHUNK_CHARS
                units.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            if sent:
                units.append(sent)
    return units


def chunk_page(text: str) -> list[str]:
    """
    Cümleleri sırayla CHUNK_CHARS'a kadar biriktirir. Yeni parça, öncekinin son
    ~CHUNK_OVERLAP karakterlik cümleleriyle başlar. Parçalar sayfa sınırını aşmaz.
    """
    units = split_units(text)
    chunks, cur = [], []
    for u in units:
        if cur and len(" ".join(cur + [u])) > CHUNK_CHARS:
            chunks.append(" ".join(cur))
            tail, size = [], 0
            for prev in reversed(cur):              # örtüşme: sondan geriye ~CHUNK_OVERLAP karakter
                if size + len(prev) > CHUNK_OVERLAP:
                    break
                tail.insert(0, prev)
                size += len(prev) + 1
            cur = tail
        cur.append(u)
    if cur:
        last = " ".join(cur)
        if chunks and len(last) < MIN_CHUNK_CHARS:
            chunks[-1] = chunks[-1] + " " + last
        else:
            chunks.append(last)
    return chunks


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def build_pages(pdf: Path) -> tuple[list[tuple[int, str]], dict[str, list[int]]]:
    """İndekslenecek sayfalar + atlanan sayfalar ({"metinsiz": [...], "ara_adim": [...]})."""
    pages = page_texts(pdf)
    keep, skipped = [], {"metinsiz": [], "ara_adim": []}
    for i, (page_no, text) in enumerate(pages):
        if len(text) < MIN_PAGE_CHARS:
            skipped["metinsiz"].append(page_no)
            continue
        if i + 1 < len(pages) and len(text) <= BUILD_MAX_CHARS:
            nxt = pages[i + 1][1]
            w, wn = _words(text), _words(nxt)
            if w and len(nxt) >= len(text) and len(w & wn) / len(w) >= BUILD_CONTAINMENT:
                skipped["ara_adim"].append(page_no)
                continue
        keep.append((page_no, text))
    return keep, skipped


def build_chunks() -> list[dict]:
    """docs/<konu>/*.pdf -> parça listesi (metin + metadata). Sıralama deterministik."""
    chunks = []
    for pdf in sorted(DOCS.glob("*/*.pdf")):
        topic = pdf.parent.name
        pages, _ = build_pages(pdf)
        for page_no, text in pages:
            for idx, chunk in enumerate(chunk_page(text)):
                chunk = re.sub(r"\s{2,}", " ", _CONTROL.sub("", chunk)).strip()
                if not chunk or sum(ch.isalpha() for ch in chunk) / len(chunk) < MIN_ALPHA_RATIO:
                    continue          # şekilden kalan anlamsız parça
                chunks.append({
                    "chunk_id": f"{pdf.stem}_p{page_no}_c{idx}",
                    "topic": topic, "source": pdf.name, "page": page_no,
                    "chunk_index": idx, "text": chunk,
                })
    return chunks


# --------------------------------------------------------------------------
# 3) Embedding ve ChromaDB
# --------------------------------------------------------------------------
_EMBEDDER = None


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cpu")
        _EMBEDDER.max_seq_length = 512
    return _EMBEDDER


def embed(texts: list[str], prefix: str, batch_size: int = 32) -> np.ndarray:
    model = get_embedder()
    vecs = model.encode([prefix + t for t in texts], batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=len(texts) > 50)
    return np.asarray(vecs, dtype=np.float32)


def get_collection(create: bool = False):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    if create:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        return client.create_collection(
            COLLECTION,
            metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL,
                      "chunk_chars": CHUNK_CHARS, "chunk_overlap": CHUNK_OVERLAP},
        )
    return client.get_collection(COLLECTION)


def build_index() -> None:
    import pandas as pd

    lines = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    t0 = time.perf_counter()
    chunks = build_chunks()
    if not chunks:
        raise SystemExit("docs/ altında PDF bulunamadı. Önce: python download_docs.py")
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id'ler benzersiz olmalı"
    log(f"Parçalama: {len(chunks)} parça ({time.perf_counter() - t0:.1f} sn)")
    log(f"Ayarlar: CHUNK_CHARS={CHUNK_CHARS}, CHUNK_OVERLAP={CHUNK_OVERLAP}, "
        f"MIN_CHUNK_CHARS={MIN_CHUNK_CHARS}, MIN_PAGE_CHARS={MIN_PAGE_CHARS}")

    t1 = time.perf_counter()
    vecs = embed([c["text"] for c in chunks], PASSAGE_PREFIX)
    log(f"Embedding: {EMBED_MODEL}, boyut {vecs.shape[1]} ({time.perf_counter() - t1:.1f} sn)")

    col = get_collection(create=True)
    B = 500
    for i in range(0, len(chunks), B):
        part = chunks[i:i + B]
        col.add(
            ids=[c["chunk_id"] for c in part],
            embeddings=vecs[i:i + B].tolist(),
            documents=[c["text"] for c in part],
            metadatas=[{k: c[k] for k in ("topic", "source", "page", "chunk_index")} for c in part],
        )
    log(f"ChromaDB: '{COLLECTION}' koleksiyonu, {col.count()} kayıt -> {CHROMA_DIR.relative_to(ROOT)}/")

    df = pd.DataFrame(chunks)
    df["chars"] = df["text"].str.len()
    CHUNKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CHUNKS_CSV, index=False, encoding="utf-8")
    log(f"Parça listesi: {CHUNKS_CSV.relative_to(ROOT)} (QA seti hazırlanırken beklenen chunk ID buradan seçilir)")

    log("\n--- Konu ve dosya bazında ---")
    by_file = df.groupby(["topic", "source"]).agg(parca=("chunk_id", "size"), sayfa=("page", "nunique"),
                                                  ort_karakter=("chars", "mean"))
    log(by_file.round(0).astype(int).to_string())
    by_topic = df.groupby("topic").agg(parca=("chunk_id", "size"), ort_karakter=("chars", "mean"))
    log("\n" + by_topic.round(0).astype(int).to_string())
    log(f"\nParça uzunluğu: ort {df.chars.mean():.0f}, medyan {df.chars.median():.0f}, "
        f"min {df.chars.min()}, max {df.chars.max()} karakter")
    skipped = {pdf.name: build_pages(pdf)[1] for pdf in sorted(DOCS.glob("*/*.pdf"))}
    for kind, label in [("metinsiz", "metinsiz sayfa"), ("ara_adim", "slayt ara adımı (sonraki sayfada tekrar ediyor)")]:
        n = sum(len(v[kind]) for v in skipped.values())
        log(f"Atlanan {label}: {n}  " + ", ".join(f"{k}: {len(v[kind])}" for k, v in skipped.items() if v[kind]))

    log("\n--- Örnek aramalar ---")
    for q, topic in DEMO_QUERIES:
        log(f"\nSorgu: {q}   [filtre: {topic or 'yok'}]")
        for r in doc_search(q, topic=topic, k=3):
            log(f"  {r['rank']}. {r['score']:.3f}  {r['chunk_id']:<28} [{r['topic']}]  {r['text'][:80]}...")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapor: {REPORT.relative_to(ROOT)}")


DEMO_QUERIES = [
    ("Why does backpropagation use the chain rule?", "deep_learning"),
    ("Backpropagation neden zincir kuralını kullanır?", "deep_learning"),
    ("SVM'de margin nedir?", "machine_learning"),
    ("Uniform cost search nasıl çalışır?", "search_algorithms"),
    ("Word2Vec skip-gram modeli nedir?", "nlp"),
    ("Backpropagation neden zincir kuralını kullanır?", None),
]


# --------------------------------------------------------------------------
# 4) Konu filtreli arama
# --------------------------------------------------------------------------
_COLLECTION = None


def doc_search(query: str, topic: str | list[str] | None = None, k: int = 5) -> list[dict]:
    """
    Sorguya en benzer k parçayı döndürür.
        topic = "nlp"                  -> yalnızca o konunun parçaları (metadata filtresi)
        topic = ["nlp", "deep_learning"] -> bu konulardan herhangi biri
        topic = None                   -> filtresiz, tüm notlar
    Her sonuç: rank, chunk_id, topic, source, page, score (kosinüs benzerliği), text
    """
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = get_collection()
    where = None
    if isinstance(topic, str):
        where = {"topic": topic}
    elif topic:
        where = {"topic": {"$in": list(topic)}} if len(topic) > 1 else {"topic": topic[0]}
    qvec = embed([query], QUERY_PREFIX)[0].tolist()
    res = _COLLECTION.query(query_embeddings=[qvec], n_results=k, where=where,
                            include=["documents", "metadatas", "distances"])
    out = []
    for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
        out.append({"rank": rank, "chunk_id": cid, "topic": meta["topic"], "source": meta["source"],
                    "page": meta["page"], "score": round(1 - dist, 4), "text": doc})
    return out


def stats() -> None:
    col = get_collection()
    metas = col.get(include=["metadatas"])["metadatas"]
    from collections import Counter

    print(f"Koleksiyon '{COLLECTION}': {col.count()} parça | ayarlar: {col.metadata}")
    for t, n in sorted(Counter(m["topic"] for m in metas).items()):
        print(f"  {t:<18} {n}")


def main() -> None:
    ap = argparse.ArgumentParser(description="StudyRoute RAG pipeline")
    ap.add_argument("command", choices=["index", "search", "stats"])
    ap.add_argument("query", nargs="?", help="search için sorgu")
    ap.add_argument("--topic", help="konu filtresi (örn. nlp); virgülle birden fazla")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    if args.command == "index":
        build_index()
    elif args.command == "stats":
        stats()
    else:
        if not args.query:
            ap.error('search için sorgu yazın: python rag_pipeline.py search "soru"')
        topic = args.topic.split(",") if args.topic and "," in args.topic else args.topic
        for r in doc_search(args.query, topic=topic, k=args.k):
            print(f"{r['rank']}. {r['score']:.3f}  {r['chunk_id']}  [{r['topic']} | {r['source']} s.{r['page']}]")
            print(f"   {r['text'][:200]}...\n")


if __name__ == "__main__":
    main()
