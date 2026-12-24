"""
llm_client.py - LLM'leri MCP araçlarına bağlayan istemci
========================================================
Kullanıcı yalnızca LLM ile konuşur; LLM hangi aracı çağıracağına kendisi karar verir ve
araçları MCP sunucusu (mcp_server.py) üzerinden çağırır. Tüm modeller AYNI araç
uygulamalarını kullanır; yalnızca model değişir.

Sağlayıcılar (hepsi OpenAI uyumlu Chat Completions API'si sunar, tek adaptör yeter):
    gemini   Google Gemini              GEMINI_API_KEY   (Google AI Studio)
    groq     Groq (OpenAI GPT-OSS 120B) GROQ_API_KEY     (console.groq.com)
    claude   Anthropic Claude           ANTHROPIC_API_KEY  - isteğe bağlı
    openai   OpenAI GPT                 OPENAI_API_KEY     - isteğe bağlı
    grok     xAI Grok                   XAI_API_KEY        - isteğe bağlı
Model adları .env dosyasından değiştirilebilir (GEMINI_MODEL, GROQ_MODEL, ...).

Komut satırı:
    python llm_client.py check                           # anahtarlar ve bağlantı kontrolü
    python llm_client.py models gemini                   # sağlayıcının kullanılabilir modelleri
    python llm_client.py ask "Backprop neden zincir kuralını kullanır?" --provider gemini
    python llm_client.py ask "Bu notlarda backprop nasıl anlatılmış?" --provider groq --pdf notlarim.pdf

Diğer modüller (app.py, evaluate.py):
    assistant = StudyAssistant()          # MCP sunucusunu bir kez başlatır, açık tutar
    result = assistant.ask(question, provider="gemini", file_id=None)
    assistant.close()
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
RUN_LOG = ROOT / "logs" / "llm_runs.jsonl"

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv yoksa ortam değişkenleri doğrudan kullanılır
    pass

# --------------------------------------------------------------------------
# Sağlayıcılar
# --------------------------------------------------------------------------
PROVIDERS = {
    "gemini": {"label": "Google Gemini", "key_env": "GEMINI_API_KEY", "model_env": "GEMINI_MODEL",
               "default_model": "gemini-flash-lite-latest",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    # Groq, OpenAI'nin açık ağırlıklı GPT-OSS modelini çalıştırır. gpt-oss bir "düşünen" modeldir;
    # reasoning_effort=low düşünme token'larını azaltır (ücretsiz katmanın dakikalık token sınırı düşük).
    "groq": {"label": "Groq (GPT-OSS)", "key_env": "GROQ_API_KEY", "model_env": "GROQ_MODEL",
             "default_model": "openai/gpt-oss-120b",
             "base_url": "https://api.groq.com/openai/v1",
             "extra": {"reasoning_effort": "low"}},
    # Abacus.AI RouteLLM: tek anahtar (ABACUS_API_KEY) ile GPT ve Claude; model adı her istekte gönderilir.
    # Otomatik yönlendirme ("route-llm") KULLANILMAZ: değerlendirmede her soru aynı modelle cevaplanmalı.
    "abacus_gpt": {"label": "OpenAI GPT (Abacus)", "key_env": "ABACUS_API_KEY", "model_env": "ABACUS_GPT_MODEL",
                   "default_model": "", "base_url": "https://routellm.abacus.ai/v1"},
    "abacus_claude": {"label": "Anthropic Claude (Abacus)", "key_env": "ABACUS_API_KEY",
                      "model_env": "ABACUS_CLAUDE_MODEL", "default_model": "",
                      "base_url": "https://routellm.abacus.ai/v1"},
    "claude": {"label": "Anthropic Claude", "key_env": "ANTHROPIC_API_KEY", "model_env": "ANTHROPIC_MODEL",
               "default_model": "claude-haiku-5-5",
               "base_url": "https://api.anthropic.com/v1/"},
    "openai": {"label": "OpenAI GPT", "key_env": "OPENAI_API_KEY", "model_env": "OPENAI_MODEL",
               "default_model": "gpt-4.1-mini", "base_url": None},
    "grok": {"label": "xAI Grok", "key_env": "XAI_API_KEY", "model_env": "XAI_MODEL",
             "default_model": "grok-4-fast-non-reasoning",
             "base_url": "https://api.x.ai/v1"},
}

MAX_TOOL_ROUNDS = 6        # bir soruda en fazla kaç kez araç çağırma turu
MAX_ANSWER_TOKENS = 1500   # cevap uzunluğu sınırı (Gemini'de "düşünme" token'ları da buna dahil)
TEMPERATURE = 0.2          # düşük: aynı soruya tutarlı cevap
RETRIES = 4                # 429 (istek sınırı) ve geçici hatalarda tekrar deneme sayısı
MAX_RETRY_WAIT = 120       # sn; sunucu daha uzun bekleme isterse günlük kota bitmiş sayılır


def provider_config(name: str) -> dict:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {name}. Options: {list(PROVIDERS)}")
    p = dict(PROVIDERS[name])
    p["name"] = name
    p["api_key"] = os.getenv(p["key_env"], "").strip()
    p["model"] = os.getenv(p["model_env"], "").strip() or p["default_model"]
    return p


def selected_providers() -> list[str]:
    """STUDYROUTE_PROVIDERS ile seçilen sağlayıcılar (boşsa boş liste = hepsi)."""
    return [x.strip() for x in os.getenv("STUDYROUTE_PROVIDERS", "").split(",") if x.strip()]


def available_providers() -> list[str]:
    """Anahtarı ve modeli .env'de tanımlı olan sağlayıcılar.

    STUDYROUTE_PROVIDERS (ör. "gemini,abacus_gpt,abacus_claude") verilirse yalnızca bunlar, bu sırayla
    kullanılır (arayüz, pdf-demo, hakem seçimi)."""
    ok = [n for n in PROVIDERS if provider_config(n)["api_key"] and provider_config(n)["model"]]
    wanted = selected_providers()
    return [n for n in wanted if n in ok] if wanted else ok


def make_client(cfg: dict):
    from openai import OpenAI

    if not cfg["api_key"]:
        raise RuntimeError(f"{cfg['key_env']} is not set. Add it to the .env file (see .env.example).")
    return OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], max_retries=0, timeout=120)


# --------------------------------------------------------------------------
# Sistem talimatı
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are StudyRoute, a study assistant for an AI course. Answer ONLY from the
material returned by your tools, never from general knowledge.

LANGUAGE: Reply in the SAME language as the user's question. English question -> English answer.
Turkish question -> Turkish answer (keep technical terms in English where the lecture notes use them).
The tool results are in English; that does not change the answer language.

Lecture-notes questions (no uploaded file):
1. Call topic_detect with the user's question, unchanged.
2. Call doc_search. Write the query in English (the notes are in English). Use the detected topic
   as the filter. If low_confidence is true, use the top two topics separated by a comma
   (e.g. "nlp,deep_learning") instead of a single topic.
3. If the passages do not contain the answer, you may call doc_search ONCE more with a different
   query or without a topic filter.
4. Answer using the passages. Cite every source you use as (source, page), e.g. (backprop.pdf, s.2).
   If the notes do not contain the answer, say so clearly instead of guessing.

Uploaded-file questions (the message contains a file_id):
- Call file_read with that file_id and the user's question. Do NOT use topic_detect or doc_search.
- Answer only from the file and cite pages as (s.N). If the file does not cover it, say so.

Be concise: a short explanation (about 3-8 sentences), formulas only when they help."""


def user_message(question: str, file_id: str | None) -> str:
    if file_id:
        return f"[Uploaded file_id: {file_id}]\n{question}"
    return question


# --------------------------------------------------------------------------
# MCP araçlarını OpenAI "tools" biçimine çevirme
# --------------------------------------------------------------------------
def _arg_docs(description: str) -> dict[str, str]:
    """Araç açıklamasındaki 'Args:' bölümünden parametre açıklamalarını çıkarır."""
    docs, current = {}, None
    in_args = False
    for line in (description or "").splitlines():
        if line.strip() == "Args:":
            in_args = True
            continue
        if not in_args:
            continue
        m = re.match(r"^\s{4}(\w+):\s*(.*)$", line)
        if m:
            current = m.group(1)
            docs[current] = m.group(2).strip()
        elif current and line.startswith(" " * 8):
            docs[current] += " " + line.strip()
    return docs


def mcp_tool_to_openai(tool) -> dict:
    """MCP şemasını sadeleştirir (Gemini 'title' gibi alanları istemez) ve açıklama ekler."""
    docs = _arg_docs(tool.description)
    schema = tool.input_schema or {}
    props = {}
    for name, spec in schema.get("properties", {}).items():
        p = {"type": spec.get("type", "string")}
        if name in docs:
            p["description"] = docs[name]
        props[name] = p
    summary = (tool.description or "").split("\n    Args:")[0].split("\nArgs:")[0].strip()
    return {"type": "function", "function": {
        "name": tool.name, "description": summary,
        "parameters": {"type": "object", "properties": props, "required": schema.get("required", [])}}}


def _tool_payload(result) -> dict:
    if getattr(result, "structured_content", None) is not None:
        data = result.structured_content
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        return data
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}


# --------------------------------------------------------------------------
# Arka planda çalışan olay döngüsü (Streamlit eşzamanlı; MCP oturumu eşzamansız)
# --------------------------------------------------------------------------
class _LoopThread:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro, timeout: float | None = None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


# --------------------------------------------------------------------------
# Asistan
# --------------------------------------------------------------------------
class StudyAssistant:
    """MCP sunucusunu bir kez başlatır ve açık tutar; her soruyu seçilen LLM ile cevaplar."""

    def __init__(self, server_script: str = "mcp_server.py", verbose: bool = False):
        self.verbose = verbose
        self._runner = _LoopThread()
        self._stack: AsyncExitStack | None = None
        self._mcp = None
        self.tools: list[dict] = []
        self._runner.run(self._start(server_script), timeout=600)

    async def _start(self, server_script: str):
        from mcp import Client, StdioServerParameters

        self._stack = AsyncExitStack()
        params = StdioServerParameters(command=sys.executable, args=[server_script], cwd=str(ROOT))
        self._mcp = await self._stack.enter_async_context(Client(params, read_timeout_seconds=300))
        self.tools = [mcp_tool_to_openai(t) for t in (await self._mcp.list_tools()).tools]

    async def _call_tool(self, name: str, args: dict) -> dict:
        return _tool_payload(await self._mcp.call_tool(name, args))

    def close(self):
        if self._stack is not None:
            try:
                self._runner.run(self._stack.aclose(), timeout=30)
            except Exception:
                pass
        self._runner.stop()

    # ---- LLM çağrısı (tekrar denemeli) ----
    def _complete(self, client, cfg: dict, messages: list[dict], tool_choice: str = "auto"):
        from openai import APIConnectionError, APIStatusError, RateLimitError

        delay = 8
        for attempt in range(RETRIES + 1):
            try:
                return client.chat.completions.create(
                    model=cfg["model"], messages=messages, tools=self.tools, tool_choice=tool_choice,
                    temperature=TEMPERATURE, max_tokens=MAX_ANSWER_TOKENS, **cfg.get("extra", {}))
            except RateLimitError as e:
                wait = _retry_after(e) or delay
                # Sunucu 2 dakikadan uzun beklememizi istiyorsa bu dakikalık değil GÜNLÜK kota demektir:
                # beklemek yerine hemen dur (evaluate.py kaldığı yerden devam edebilir).
                if wait > MAX_RETRY_WAIT:
                    raise RuntimeError(f"rate limit reached (429): daily quota exhausted, retry after "
                                       f"~{wait / 60:.0f} min. {_short(e)}")
                if attempt == RETRIES:
                    raise RuntimeError(f"rate limit reached (429). Please wait a minute and try again. {_short(e)}")
                if self.verbose:
                    print(f"  [429] {wait:.0f} sn bekleniyor...", file=sys.stderr)
                time.sleep(wait)
                delay = min(delay * 2, 60)
            except (APIConnectionError, APIStatusError) as e:
                status = getattr(e, "status_code", None)
                if attempt == RETRIES or (status is not None and status < 500):
                    raise RuntimeError(f"API error ({status}): {_short(e)}")
                time.sleep(delay)
                delay = min(delay * 2, 60)

    # ---- Bir soru ----
    def ask(self, question: str, provider: str = "gemini", file_id: str | None = None,
            log: bool = True, tag: str = "") -> dict:
        cfg = provider_config(provider)
        if not cfg["model"]:
            raise RuntimeError(f"{cfg['model_env']} is not set. Add the model name to the .env file.")
        client = make_client(cfg)
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(question, file_id)}]
        trace, retrieved = [], []
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        llm_calls, answer, t0 = 0, "", time.perf_counter()

        for round_no in range(MAX_TOOL_ROUNDS + 1):
            # İlk turda araç çağrısı zorunlu: model notlara bakmadan "ezberden" cevap veremez
            # (Adım 13'te GPT-4.1 iki soruda araçsız cevap verip uydurma kaynak gösterdi).
            resp = self._complete(client, cfg, messages, "required" if round_no == 0 else "auto")
            llm_calls += 1
            if resp.usage:
                usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
                usage["completion_tokens"] += resp.usage.completion_tokens or 0
            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                break
            # Asistan mesajı geri gönderilirken araç çağrılarının ek alanları korunur:
            # Gemini, "thought signature"ı tool_calls[].extra_content içinde ister.
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                t1 = time.perf_counter()
                try:
                    result = self._runner_call(name, args)
                except Exception as e:  # araç hatası modele bildirilir, model düzeltebilir
                    result = {"error": f"{type(e).__name__}: {e}"}
                ms = round((time.perf_counter() - t1) * 1000)
                trace.append({"tool": name, "args": args, "ms": ms, "summary": _summarize(name, result)})
                if name == "doc_search":
                    retrieved.extend(r["chunk_id"] for r in result.get("results", []))
                if self.verbose:
                    print(f"  -> {name}({json.dumps(args, ensure_ascii=False)})  {trace[-1]['summary']}",
                          file=sys.stderr)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
        else:
            answer = answer or "(Tool call limit reached; no answer was produced.)"

        out = {
            "question": question, "provider": provider, "model": cfg["model"], "file_id": file_id,
            "answer": answer, "tool_calls": trace, "n_tool_calls": len(trace), "n_llm_calls": llm_calls,
            "retrieved_chunk_ids": retrieved, "detected_topic": next(
                (t["summary"].get("topic") for t in trace if t["tool"] == "topic_detect"), None),
            "usage": usage, "seconds": round(time.perf_counter() - t0, 2), "tag": tag,
        }
        if log:
            RUN_LOG.parent.mkdir(exist_ok=True)
            row = dict(out, time=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(RUN_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out

    def _runner_call(self, name: str, args: dict) -> dict:
        # ask() ana iş parçacığında çalışır; MCP oturumu arka plan döngüsünde yaşar.
        return self._runner.run(self._call_tool(name, args), timeout=300)


def _summarize(name: str, result: dict) -> dict:
    if "error" in result:
        return {"error": str(result["error"])[:120]}
    if name == "topic_detect":
        return {"topic": result.get("topic"), "confidence": result.get("confidence"),
                "low_confidence": result.get("low_confidence")}
    if name == "doc_search":
        return {"topic_filter": result.get("topic_filter"),
                "chunk_ids": [r["chunk_id"] for r in result.get("results", [])]}
    if name == "file_read":
        return {"pages_returned": result.get("pages_returned"), "chars": len(result.get("text", ""))}
    return {}


def _retry_after(err) -> float | None:
    """Bekleme süresi: önce 'retry-after' başlığı, yoksa hata metnindeki 'try again in 12m30.5s' kalıbı."""
    try:
        v = err.response.headers.get("retry-after")
        if v:
            return float(v)
    except Exception:
        pass
    m = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", str(err))
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + se
    return None


def _short(err) -> str:
    return str(err).replace("\n", " ")[:300]


# --------------------------------------------------------------------------
# Yüklenen PDF
# --------------------------------------------------------------------------
def save_upload(data: bytes, original_name: str) -> str:
    """Yüklenen PDF'i uploads/ klasörüne güvenli bir adla kaydeder; file_id döner."""
    if not data.startswith(b"%PDF-"):
        raise ValueError("The file is not a PDF.")
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(original_name).stem)[:40].strip("_") or "file"
    file_id = f"u{uuid.uuid4().hex[:8]}_{stem}.pdf"
    UPLOADS.mkdir(exist_ok=True)
    (UPLOADS / file_id).write_bytes(data)
    return file_id


# --------------------------------------------------------------------------
# Komut satırı
# --------------------------------------------------------------------------
def cmd_check() -> None:
    print("Sağlayıcı kontrolü (.env):")
    for name in PROVIDERS:
        cfg = provider_config(name)
        if not cfg["api_key"]:
            print(f"  {name:<14} anahtar yok ({cfg['key_env']})")
            continue
        if not cfg["model"]:
            print(f"  {name:<14} model adı yok ({cfg['model_env']})")
            continue
        try:
            client = make_client(cfg)
            # "Düşünen" modeller cevaptan önce token harcar; bu yüzden sınır 20 değil 300.
            r = client.chat.completions.create(model=cfg["model"], max_tokens=300, **cfg.get("extra", {}),
                                               messages=[{"role": "user", "content": "Reply with: OK"}])
            print(f"  {name:<14} BAĞLANTI TAMAM  model={cfg['model']}  cevap={r.choices[0].message.content!r}")
        except Exception as e:
            print(f"  {name:<14} HATA  model={cfg['model']}  {_short(e)}")


def cmd_models(name: str) -> None:
    cfg = provider_config(name)
    client = make_client(cfg)
    ids = sorted(m.id for m in client.models.list())
    if name.startswith("abacus"):  # RouteLLM yüzlerce model listeler; ilgili aileyi göster
        fam = ("gpt", "o3", "o4") if name == "abacus_gpt" else ("claude",)
        ids = [i for i in ids if i.lower().startswith(fam)]
    print(f"{cfg['label']} modelleri ({len(ids)}):")
    for i in ids:
        print(" ", i)


def cmd_ask(question: str, provider: str, pdf: str | None) -> None:
    file_id = None
    if pdf:
        file_id = save_upload(Path(pdf).read_bytes(), Path(pdf).name)
        print(f"Yüklendi: {file_id}", file=sys.stderr)
    assistant = StudyAssistant(verbose=True)
    try:
        r = assistant.ask(question, provider=provider, file_id=file_id, tag="cli")
    finally:
        assistant.close()
    print(f"\n[{r['provider']} | {r['model']}] {r['n_tool_calls']} araç çağrısı, {r['n_llm_calls']} LLM çağrısı, "
          f"{r['usage']['prompt_tokens']}+{r['usage']['completion_tokens']} token, {r['seconds']} sn\n")
    print(r["answer"])


def main() -> None:
    ap = argparse.ArgumentParser(description="StudyRoute LLM istemcisi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="anahtarları ve bağlantıyı kontrol et")
    m = sub.add_parser("models", help="sağlayıcının modellerini listele")
    m.add_argument("provider", choices=list(PROVIDERS))
    a = sub.add_parser("ask", help="bir soru sor")
    a.add_argument("question")
    a.add_argument("--provider", default="gemini", choices=list(PROVIDERS))
    a.add_argument("--pdf", help="soruyu bu PDF'e göre cevapla (yükleme yolu)")
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check()
    elif args.cmd == "models":
        cmd_models(args.provider)
    else:
        cmd_ask(args.question, args.provider, args.pdf)


if __name__ == "__main__":
    main()
