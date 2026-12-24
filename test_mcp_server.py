"""
Adım 9 - MCP sunucusu testi
============================
mcp_server.py'yi, Claude/GPT istemcisinin yapacağı gibi alt süreç olarak başlatır ve
gerçek MCP protokolüyle konuşur:
  1. Araç listesini ve şemalarını alır (LLM'lere gönderilecek tanımlar bunlar)
  2. topic_detect, doc_search ve file_read araçlarını çağırır
  3. Hatalı girdilerde (geçersiz konu, olmayan dosya, yol atlama) düzgün hata döndüğünü kontrol eder

Çalıştırma:
    python test_mcp_server.py
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "results" / "step9_mcp_test.txt"
SAMPLE_UPLOAD = "test_backprop.pdf"   # file_read testi için docs/'tan uploads/'a kopyalanır


def tool_json(result) -> dict:
    """CallToolResult -> dict (yapılandırılmış içerik varsa onu, yoksa metni JSON olarak okur)."""
    if result.structured_content is not None:
        data = result.structured_content
        return data.get("result", data) if isinstance(data, dict) and set(data) == {"result"} else data
    return json.loads(result.content[0].text)


async def run() -> None:
    lines, failures = [], []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    def check(name: str, ok: bool, detail: str = "") -> None:
        log(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}{' - ' + detail if detail else ''}")
        if not ok:
            failures.append(name)

    uploads = ROOT / "uploads"
    uploads.mkdir(exist_ok=True)
    shutil.copy(ROOT / "docs" / "deep_learning" / "backprop.pdf", uploads / SAMPLE_UPLOAD)

    log_file = ROOT / "logs" / "mcp_calls.jsonl"
    lines_before = len(log_file.read_text(encoding="utf-8").splitlines()) if log_file.exists() else 0
    n_calls = 0

    params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], cwd=str(ROOT))
    t0 = time.perf_counter()
    async with Client(params, read_timeout_seconds=300) as client:
        original_call = client.call_tool

        async def counted_call(*a, **kw):
            nonlocal n_calls
            n_calls += 1
            return await original_call(*a, **kw)

        client.call_tool = counted_call
        log(f"Sunucuya bağlanıldı ({time.perf_counter() - t0:.1f} sn): {client.server_info.name}")

        log("\n--- 1. Araç listesi ---")
        tools = (await client.list_tools()).tools
        for t in tools:
            props = t.input_schema.get("properties", {})
            req = t.input_schema.get("required", [])
            args = ", ".join(f"{k}{'' if k in req else '?'}: {v.get('type', '')}" for k, v in props.items())
            log(f"  {t.name}({args})")
            log(f"      {t.description.splitlines()[0]}")
        check("3 araç var", {t.name for t in tools} == {"topic_detect", "doc_search", "file_read"})

        log("\n--- 2. topic_detect ---")
        for q, expected in [("Backpropagation neden zincir kuralını kullanır?", "deep_learning"),
                            ("Dijkstra ile A* arasındaki fark nedir?", "search_algorithms")]:
            r = tool_json(await client.call_tool("topic_detect", {"question": q}))
            log(f"  {q}\n      -> {r['topic']} ({r['confidence']:.2f}), düşük güven: {r['low_confidence']}, "
                f"eşik: {r['threshold']}")
            check(f"topic_detect: {expected}", r["topic"] == expected)

        log("\n--- 3. doc_search ---")
        r = tool_json(await client.call_tool("doc_search", {
            "query": "Why does backpropagation use the chain rule?", "topic": "deep_learning", "k": 5}))
        for h in r["results"]:
            log(f"  {h['rank']}. {h['score']:.3f}  {h['chunk_id']:<28} [{h['topic']} | {h['source']} s.{h['page']}]")
        check("5 sonuç döndü", len(r["results"]) == 5)
        check("hepsi deep_learning (filtre çalışıyor)", all(h["topic"] == "deep_learning" for h in r["results"]))
        check("sonuçlarda chunk_id, source, page, text var",
              all({"chunk_id", "source", "page", "text"} <= set(h) for h in r["results"]))

        r = tool_json(await client.call_tool("doc_search", {"query": "skip-gram negative sampling",
                                                            "topic": "nlp,deep_learning", "k": 4}))
        check("iki konulu filtre", {h["topic"] for h in r["results"]} <= {"nlp", "deep_learning"},
              ", ".join(h["chunk_id"] for h in r["results"]))
        r = tool_json(await client.call_tool("doc_search", {"query": "uniform cost search", "k": 3}))
        check("filtresiz arama", len(r["results"]) == 3, ", ".join(h["chunk_id"] for h in r["results"]))
        r = tool_json(await client.call_tool("doc_search", {"query": "x", "topic": "biology"}))
        check("geçersiz konu -> hata mesajı", "error" in r, r.get("error", "")[:60])

        log("\n--- 4. file_read ---")
        r = tool_json(await client.call_tool("file_read", {"file_id": SAMPLE_UPLOAD,
                                                           "query": "backpropagation"}))
        log(f"  {SAMPLE_UPLOAD}: {r.get('total_pages')} sayfa, döndürülen sayfalar {r.get('pages_returned')}, "
            f"{len(r.get('text', ''))} karakter")
        log(f"  Metnin başı: {r.get('text', '')[:120]!r}")
        check("PDF metni okundu", len(r.get("text", "")) > 500)
        r = tool_json(await client.call_tool("file_read", {"file_id": "yok_boyle_dosya.pdf"}))
        check("olmayan dosya -> hata mesajı", "error" in r, r.get("error", ""))
        r = tool_json(await client.call_tool("file_read", {"file_id": "../docs/nlp/cs224n_notes.pdf"}))
        check("yol atlama (../) engellendi", r.get("error") == "Invalid file_id.")

    log("\n--- 5. Araç çağrısı logu ---")
    rows = [json.loads(x) for x in log_file.read_text(encoding="utf-8").splitlines()[lines_before:]]
    for row in rows:
        log(f"  {row['time']}  {row['tool']:<13} {row['ms']:>5} ms  {json.dumps(row['args'], ensure_ascii=False)[:60]}")
    check("her araç çağrısı loglandı", len(rows) == n_calls, f"{len(rows)} satır / {n_calls} çağrı")

    (uploads / SAMPLE_UPLOAD).unlink(missing_ok=True)
    log(f"\nSONUÇ: {'Tüm testler geçti.' if not failures else 'Başarısız: ' + ', '.join(failures)}")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapor: {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(run())
