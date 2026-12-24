"""
mcp_server.py - StudyRoute araçlarını MCP (Model Context Protocol) üzerinden sunar
==================================================================================
Tam versiyonda Claude ve GPT-4, AYNI araç uygulamalarına bu sunucu üzerinden erişir.
Sunucu stdio üzerinden çalışır: llm_client.py onu alt süreç olarak başlatır ve
JSON-RPC mesajlarıyla konuşur. (Elle çalıştırmaya gerek yoktur; test için:
python test_mcp_server.py)

Araçlar (proje dokümanı, Bölüm 3):
    topic_detect(question)            -> tahmin edilen konu + güven skoru      (ml_model.py)
    doc_search(query, topic, k)       -> konu filtreli, sıralı ders notu parçaları (rag_pipeline.py)
    file_read(file_id, query)         -> bu oturumda yüklenen PDF'in metni       (uploads/)

Her araç çağrısı logs/mcp_calls.jsonl dosyasına bir satır olarak yazılır.

ÖNEMLİ: stdio sunucusunda stdout, protokol mesajlarına ayrılmıştır. Bu dosyada ve
çağırdığı modüllerde print() ile stdout'a yazı YAZILMAMALI (loglar stderr'e gider).
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

import ml_model
import rag_pipeline

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
LOG_FILE = ROOT / "logs" / "mcp_calls.jsonl"

TOPICS = ["deep_learning", "machine_learning", "nlp", "optimization", "search_algorithms"]
MAX_K = 10
FILE_READ_MAX_CHARS = 12000          # LLM'e tek seferde gönderilecek en fazla PDF metni
FILE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,80}\.pdf$")   # yol atlamasına (../) izin vermez

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[mcp_server] %(message)s")
log = logging.getLogger("studyroute")

mcp = MCPServer(
    name="studyroute",
    instructions=(
        "StudyRoute ders asistanı araçları. Ders notu sorularında önce topic_detect ile konuyu bul, "
        "sonra doc_search ile o konuda ara. Yüklenen PDF sorularında file_read kullan."
    ),
)


def _log_call(tool: str, args: dict, result_summary: dict, started: float) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": tool, "args": args,
           "ms": round((time.perf_counter() - started) * 1000), **result_summary}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Araç 1: topic_detect
# --------------------------------------------------------------------------
@mcp.tool()
def topic_detect(question: str) -> dict:
    """Classify a study question into one of the lecture-note topics.

    Returns the predicted topic (deep_learning, machine_learning, nlp, optimization or
    search_algorithms), its confidence (0-1), and the next most likely topics.
    If low_confidence is true, the prediction is unreliable: search without a topic
    filter or in the top two topics instead of trusting the single label.

    Args:
        question: The user's question, exactly as asked.
    """
    started = time.perf_counter()
    res = ml_model.predict_topic(question)
    res["threshold"] = ml_model.load_model()[1]["low_confidence_threshold"]
    _log_call("topic_detect", {"question": question},
              {"topic": res["topic"], "confidence": res["confidence"]}, started)
    return res


# --------------------------------------------------------------------------
# Araç 2: doc_search
# --------------------------------------------------------------------------
@mcp.tool()
def doc_search(query: str, topic: str = "", k: int = 5) -> dict:
    """Search the indexed lecture notes and return the most relevant passages.

    Each result has a chunk_id, the source PDF, the page number, a similarity score
    and the passage text. Cite sources as (source, page) in the answer.

    Args:
        query: What to search for. Lecture notes are in English, so an English query
            usually retrieves better passages, even if the user asked in Turkish.
        topic: Topic label used as a metadata filter, normally the label returned by
            topic_detect. Several topics can be given separated by commas
            (e.g. "nlp,deep_learning"). Leave empty to search all topics.
        k: Number of passages to return (1-10, default 5).
    """
    started = time.perf_counter()
    topics = [t.strip() for t in topic.split(",") if t.strip()]
    unknown = [t for t in topics if t not in TOPICS]
    if unknown:
        result = {"error": f"Unknown topic(s): {unknown}. Valid topics: {TOPICS}", "results": []}
        _log_call("doc_search", {"query": query, "topic": topic, "k": k}, {"error": True}, started)
        return result
    k = max(1, min(int(k), MAX_K))
    hits = rag_pipeline.doc_search(query, topic=topics or None, k=k)
    result = {"query": query, "topic_filter": topics or "none", "results": hits}
    _log_call("doc_search", {"query": query, "topic": topic, "k": k},
              {"chunk_ids": [h["chunk_id"] for h in hits]}, started)
    return result


# --------------------------------------------------------------------------
# Araç 3: file_read
# --------------------------------------------------------------------------
def _pdf_pages(path: Path) -> list[tuple[int, str]]:
    return [(p, t) for p, t in rag_pipeline.page_texts(path) if t.strip()]


_STOP = {"the", "and", "for", "are", "how", "what", "why", "does", "this", "that", "with", "from",
         "nedir", "nasıl", "neden", "bir", "ile", "için", "olan", "bu", "ne", "mi", "notlarda", "notlarımda"}


def _select_pages(pages: list[tuple[int, str]], query: str) -> list[tuple[int, str]]:
    """
    Uzun PDF için sayfa seçimi: sorguyla ortak (yaygın olmayan) kelimesi olan sayfalar,
    ortak kelime sayısına göre sıralanır. Hiçbir sayfa eşleşmezse belgenin baştan sayfaları
    döner. (Basit ve indekssiz: yüklenen dosya ChromaDB'ye eklenmez - doküman şartı.)
    """
    q = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2 and w not in _STOP}
    scored = [(len(q & set(re.findall(r"\w+", t.lower()))), i, (p, t)) for i, (p, t) in enumerate(pages)]
    matched = [pt for score, _, pt in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0]
    return matched or pages


@mcp.tool()
def file_read(file_id: str, query: str = "") -> dict:
    """Read the text of a PDF that the user uploaded in the current session.

    Short files are returned in full. For long files, only the pages most related to
    the query are returned (up to about 12,000 characters), each marked with its page number.
    This tool does not use the lecture-note index or the topic classifier.

    Args:
        file_id: The uploaded file's ID, as given in the user's message (e.g. "u3f9a1c2_notes.pdf").
        query: The user's question; used to pick the relevant pages of a long PDF.
    """
    started = time.perf_counter()
    if not FILE_ID_PATTERN.match(file_id):
        _log_call("file_read", {"file_id": file_id}, {"error": True}, started)
        return {"error": "Invalid file_id."}
    path = UPLOADS / file_id
    if not path.exists():
        available = sorted(p.name for p in UPLOADS.glob("*.pdf")) if UPLOADS.exists() else []
        _log_call("file_read", {"file_id": file_id}, {"error": True}, started)
        return {"error": f"No uploaded file with id {file_id}.", "available_files": available}

    pages = _pdf_pages(path)
    total = sum(len(t) for _, t in pages)
    if not pages:
        _log_call("file_read", {"file_id": file_id}, {"error": True}, started)
        return {"error": "No text layer found in this PDF (it may be scanned). OCR is not supported."}

    selected = pages if total <= FILE_READ_MAX_CHARS else _select_pages(pages, query)
    out, used = [], 0
    for p, t in selected:
        if used + len(t) > FILE_READ_MAX_CHARS and out:
            break
        out.append((p, t[:FILE_READ_MAX_CHARS]))
        used += len(out[-1][1])
    out.sort()                                   # okuma kolaylığı için sayfa sırasına geri dön
    text = "\n\n".join(f"[page {p}]\n{t}" for p, t in out)
    _log_call("file_read", {"file_id": file_id, "query": query},
              {"pages_returned": [p for p, _ in out], "chars": len(text)}, started)
    return {"file_id": file_id, "total_pages": len(pages), "pages_returned": [p for p, _ in out],
            "truncated": len(out) < len(pages), "text": text}


def warm_up() -> None:
    """Modelleri sunucu açılırken yükler; ilk araç çağrısı beklemesin."""
    t0 = time.perf_counter()
    ml_model.load_model()
    rag_pipeline.doc_search("warm up", k=1)
    log.info(f"Modeller yüklendi ({time.perf_counter() - t0:.1f} sn). Araçlar hazır: "
             "topic_detect, doc_search, file_read")


if __name__ == "__main__":
    warm_up()
    mcp.run("stdio")
