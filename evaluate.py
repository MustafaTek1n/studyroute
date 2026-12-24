"""
evaluate.py - Sınıflandırma, retrieval ve uçtan uca değerlendirme (Adım 13)
==========================================================================
Komutlar (sırayla):
    python evaluate.py classification          # sınıflandırıcı: test seti özeti + QA sorularında yönlendirme
    python evaluate.py retrieval               # Recall@3, Recall@5, MRR@5 (LLM kullanmaz)
    python evaluate.py e2e --provider gemini   # QA setini tam akıştan geçirir (kaldığı yerden devam eder)
    python evaluate.py e2e --provider abacus_gpt
    python evaluate.py e2e --provider abacus_claude
    python evaluate.py judge [--redo gemini]   # cevaplara 0/1/2 ön puan (çapraz LLM değerlendirmesi)
    python evaluate.py pdf-demo                # yüklenen PDF yolu: bir soru, tüm etkin modeller
    python evaluate.py report                  # tüm sonuçların özeti

Retrieval değerlendirmesi (doküman 7.1): filtre = DOĞRU konu etiketi; beklenen parça ilk 3 / ilk 5'te mi?
    MRR@5: beklenen parça k. sıradaysa 1/k, ilk 5'te yoksa 0; sorular üzerinden ortalama.
    "katı"  = yalnızca expected_chunk_id;  "esnek" = acceptable_chunk_ids (örtüşen komşu parça dahil).
    Karşılaştırma için ek ayarlar: filtresiz, sınıflandırıcının tahmini ve talimattaki kural (düşük güvende ilk iki konu).

Uçtan uca (doküman 7.2): soru -> LLM -> MCP araçları (topic_detect, doc_search) -> cevap.
    Puan: 0 = yanlış/eksik, 1 = kısmen doğru, 2 = doğru ve tam.
    'judge' seçili modellerin (STUDYROUTE_PROVIDERS) her cevabını iki hakeme de puanlatır; nihai puan
    hakemlerin ortalamasıdır (hakem sertliği ve kendini kayırma hakem matrisinde görünür). Cevap
    değişmişse (answer_hash) yeniden puanlanır (kendi cevabını kayırma riskini azaltır) ve
    results/step13_scores.csv dosyasına yazar. final_score sütunu ön puanla doldurulur; elle kontrol edip
    gerekirse değiştirin. 'report' final_score'u kullanır.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
QA = ROOT / "data" / "qa_set.csv"
RESULTS = ROOT / "results"
SCORES = RESULTS / "step13_scores.csv"
TOPICS = ["deep_learning", "machine_learning", "nlp", "optimization", "search_algorithms"]
K = 5


def load_qa() -> pd.DataFrame:
    qa = pd.read_csv(QA, encoding="utf-8")
    if "acceptable_chunk_ids" not in qa:
        qa["acceptable_chunk_ids"] = qa["expected_chunk_id"]
    qa["acceptable"] = qa["acceptable_chunk_ids"].str.split(";")
    return qa


def e2e_file(provider: str) -> Path:
    return RESULTS / f"step13_e2e_{provider}.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def rank_of(ids: list[str], targets: list[str]) -> int | None:
    for i, cid in enumerate(ids, 1):
        if cid in targets:
            return i
    return None


def metrics(ranks: list[int | None]) -> dict:
    r = [x for x in ranks]
    n = len(r)
    return {"Recall@3": sum(x is not None and x <= 3 for x in r) / n,
            "Recall@5": sum(x is not None and x <= 5 for x in r) / n,
            "MRR@5": sum((1 / x) if x is not None and x <= 5 else 0 for x in r) / n}


class Logger:
    def __init__(self):
        self.lines = []

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.lines.append(msg)

    def save(self, path: Path) -> None:
        RESULTS.mkdir(exist_ok=True)
        path.write_text("\n".join(self.lines), encoding="utf-8")
        print(f"\nRapor: {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# 1) Sınıflandırma
# --------------------------------------------------------------------------
def cmd_classification() -> None:
    import ml_model

    log = Logger()
    test_res = RESULTS / "step5_test_results.csv"
    if test_res.exists():
        t = pd.read_csv(test_res)
        sel = t.query("representation == @ml_model.SELECTED[0] and model == @ml_model.SELECTED[1]").iloc[0]
        log("--- Bağımsız test seti (Adım 5) ---")
        log(f"Seçilen model {ml_model.SELECTED}: Accuracy {sel.test_accuracy:.3f}, Macro-F1 {sel.test_macro_f1:.3f}")
        best = t.sort_values("test_macro_f1", ascending=False).iloc[0]
        log(f"15 kombinasyonun en iyisi: {best.representation}+{best.model} Macro-F1 {best.test_macro_f1:.3f}")

    qa = load_qa()
    meta = ml_model.load_model()[1]
    rows = []
    for r in qa.itertuples():
        p = ml_model.predict_topic(r.question)
        top2 = [p["topic"], p["alternatives"][0]["topic"]]
        rows.append({"qa_id": r.qa_id, "topic": r.topic, "pred": p["topic"], "confidence": p["confidence"],
                     "low_confidence": p["low_confidence"], "top2": ",".join(top2),
                     "correct": p["topic"] == r.topic, "in_top2": r.topic in top2,
                     "rule_filter_ok": (r.topic in top2) if p["low_confidence"] else (p["topic"] == r.topic)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "step13_classification_qa.csv", index=False, encoding="utf-8")
    log(f"\n--- QA sorularında konu yönlendirme ({len(d)} soru, eşik {meta['low_confidence_threshold']}) ---")
    log(f"Doğru (ilk tahmin): {d.correct.mean():.3f} | ilk iki içinde: {d.in_top2.mean():.3f} | "
        f"düşük güven oranı: {d.low_confidence.mean():.2f}")
    log(f"Talimattaki kuralla (düşük güvende ilk iki konu) doğru konu filtrede: {d.rule_filter_ok.mean():.3f}")
    log("Konu bazında doğruluk: " + ", ".join(f"{t} {g.correct.mean():.2f}" for t, g in d.groupby("topic")))
    if d.correct.any() and (~d.correct).any():
        log(f"Güven: doğru tahminlerde ort {d[d.correct].confidence.mean():.2f}, "
            f"yanlışlarda ort {d[~d.correct].confidence.mean():.2f}")
    log("\nFiltrenin doğru konuyu dışarıda bıraktığı sorular:")
    for r in d[~d.rule_filter_ok].itertuples():
        q = qa.set_index("qa_id").loc[r.qa_id, "question"]
        log(f"  {r.qa_id} [{r.topic} -> {r.pred} {r.confidence:.2f}] {q}")
    log.save(RESULTS / "step13_classification.txt")


# --------------------------------------------------------------------------
# 2) Retrieval
# --------------------------------------------------------------------------
def cmd_retrieval() -> None:
    import ml_model
    import rag_pipeline

    log = Logger()
    qa = load_qa()
    settings = ["true_topic", "no_filter", "predicted_topic", "routing_rule"]
    rows = []
    t0 = time.perf_counter()
    for r in qa.itertuples():
        p = ml_model.predict_topic(r.question)
        top2 = [p["topic"], p["alternatives"][0]["topic"]]
        filters = {"true_topic": r.topic, "no_filter": None, "predicted_topic": p["topic"],
                   "routing_rule": top2 if p["low_confidence"] else p["topic"]}
        row = {"qa_id": r.qa_id, "topic": r.topic, "expected_chunk_id": r.expected_chunk_id}
        for s in settings:
            hits = rag_pipeline.doc_search(r.question, topic=filters[s], k=K)
            ids = [h["chunk_id"] for h in hits]
            row[f"{s}_ids"] = ";".join(ids)
            row[f"{s}_rank_strict"] = rank_of(ids, [r.expected_chunk_id])
            row[f"{s}_rank_lenient"] = rank_of(ids, r.acceptable)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "step13_retrieval_per_question.csv", index=False, encoding="utf-8")

    log(f"Retrieval değerlendirmesi: {len(d)} soru, k={K} ({time.perf_counter() - t0:.1f} sn)")
    log("Sorgu = sorunun kendisi (Türkçe); embedding: çok dilli multilingual-e5-small\n")
    table = []
    for s in settings:
        for mode in ["strict", "lenient"]:
            m = metrics([None if pd.isna(x) else int(x) for x in d[f"{s}_rank_{mode}"]])
            table.append({"setting": s, "mode": mode, **{k: round(v, 3) for k, v in m.items()}})
    t = pd.DataFrame(table)
    t.to_csv(RESULTS / "step13_retrieval_summary.csv", index=False, encoding="utf-8")
    names = {"true_topic": "Doğru konu filtresi (doküman 7.1)", "no_filter": "Filtresiz",
             "predicted_topic": "Sınıflandırıcının tahmini", "routing_rule": "Talimattaki kural"}
    log(f"{'Ayar':<36} {'Ölçüm':<7} {'Recall@3':>9} {'Recall@5':>9} {'MRR@5':>7}")
    for x in t.itertuples():
        log(f"{names[x.setting]:<36} {x.mode:<7} {x._3:>9.3f} {x._4:>9.3f} {x._5:>7.3f}")

    log("\nKonu bazında (doğru konu filtresi, katı):")
    for topic, g in d.groupby("topic"):
        m = metrics([None if pd.isna(x) else int(x) for x in g["true_topic_rank_strict"]])
        log(f"  {topic:<18} n={len(g):<3} Recall@3 {m['Recall@3']:.2f}  Recall@5 {m['Recall@5']:.2f}  "
            f"MRR@5 {m['MRR@5']:.2f}")
    miss = d[d["true_topic_rank_lenient"].isna()]
    log(f"\nDoğru konu filtresiyle ilk 5'te bulunamayan ({len(miss)} soru):")
    qmap = qa.set_index("qa_id")["question"]
    for r in miss.itertuples():
        log(f"  {r.qa_id} beklenen {r.expected_chunk_id}\n      soru: {qmap[r.qa_id]}\n"
            f"      bulunan: {r.true_topic_ids.replace(';', ', ')}")
    log.save(RESULTS / "step13_retrieval.txt")


# --------------------------------------------------------------------------
# 3) Uçtan uca
# --------------------------------------------------------------------------
def cmd_e2e(provider: str, limit: int | None, sleep: float) -> None:
    import llm_client

    qa = load_qa()
    out = e2e_file(provider)
    done = {r["qa_id"] for r in read_jsonl(out) if not r.get("error")}
    todo = qa[~qa["qa_id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    print(f"{provider}: {len(done)} soru tamam, {len(todo)} soru çalıştırılacak.")
    if todo.empty:
        return
    assistant = llm_client.StudyAssistant()
    RESULTS.mkdir(exist_ok=True)
    try:
        for i, r in enumerate(todo.itertuples(), 1):
            try:
                res = assistant.ask(r.question, provider=provider, tag="eval")
            except Exception as e:
                msg = str(e)
                print(f"\n[{r.qa_id}] DURDU: {msg[:200]}")
                if "429" in msg or "rate limit" in msg.lower():
                    print("İstek sınırına ulaşıldı. Daha sonra aynı komutu tekrar çalıştırın; kaldığı yerden devam eder.")
                break
            row = {"qa_id": r.qa_id, **res}
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            tools = "→".join(t["tool"] for t in res["tool_calls"]) or "-"
            print(f"[{i}/{len(todo)}] {r.qa_id} {res['seconds']:>5.1f} sn  {tools}")
            if sleep:
                time.sleep(sleep)
    finally:
        assistant.close()
    n = len({x["qa_id"] for x in read_jsonl(out)})
    print(f"\n{provider}: toplam {n}/{len(qa)} soru tamam -> {out.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# 4) Puanlama (çapraz LLM ön puanı + elle kontrol)
# --------------------------------------------------------------------------
JUDGE_PROMPT = """You are grading a study assistant's answer against a reference answer written from lecture notes.

Question: {question}

Reference answer: {reference}

Assistant's answer: {answer}

Score the assistant's answer:
2 = correct and complete: contains the key points of the reference answer, nothing wrong.
1 = partially correct: some key points are right but important ones are missing, OR it contains a minor error.
0 = wrong or missing: incorrect, off-topic, says the notes do not contain the answer, or no answer.
Extra correct details beyond the reference are fine. Language (Turkish/English) does not matter.

Reply with JSON only: {{"score": 0, 1 or 2, "reason": "one short sentence"}}"""


def judge_one(client, model: str, extra: dict, question: str, reference: str, answer: str) -> tuple[int, str]:
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer or "(no answer)")
    for attempt in range(4):
        try:
            r = client.chat.completions.create(model=model, temperature=0, max_tokens=600,
                                               messages=[{"role": "user", "content": prompt}], **extra)
            text = (r.choices[0].message.content or "").strip()
            j = json.loads(text[text.find("{"): text.rfind("}") + 1])
            return int(j["score"]), str(j.get("reason", ""))[:300]
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(15 * (attempt + 1))
                continue
            if attempt == 3:
                raise
    raise RuntimeError("judge failed")


# Seçili modeller (STUDYROUTE_PROVIDERS) için: her cevabı HER İKİ hakem de puanlar (kendi cevabı dahil).
# Nihai puan = hakemlerin ortalaması. Hakem matrisi, hakem sertliğini ve kendini kayırmayı ayrıca gösterir.
# Seçili olmayan eski modeller için tek hakem: başka aileden bir model (JUDGE_PREFERENCE).
JUDGE_PREFERENCE = {
    "gemini": ["abacus_gpt", "abacus_claude", "groq"],
    "abacus_gpt": ["abacus_claude", "gemini"],
    "abacus_claude": ["abacus_gpt", "gemini"],
    "groq": ["gemini", "abacus_claude"],
}


def pick_judge(p: str, providers: list[str], available: list[str]) -> str:
    for o in JUDGE_PREFERENCE.get(p, []) + providers:
        if o != p and o in available:
            return o
    return p


def answer_hash(text: str) -> str:
    import hashlib
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()[:10]


def cmd_judge(judge_override: str | None, redo: list[str]) -> None:
    import llm_client

    qa = load_qa().set_index("qa_id")
    selected = llm_client.selected_providers()
    providers = [p for p in (selected or llm_client.PROVIDERS) if e2e_file(p).exists()]
    if not providers:
        raise SystemExit("Önce e2e çalıştırın.")
    available = [n for n in llm_client.PROVIDERS
                 if llm_client.provider_config(n)["api_key"] and llm_client.provider_config(n)["model"]]
    old = pd.read_csv(SCORES, encoding="utf-8") if SCORES.exists() else pd.DataFrame()
    old_rows = [r for r in old.to_dict("records")] if len(old) else []
    # Seçili olmayan modellerin eski puanları dosyada aynen korunur
    rows_other = [r for r in old_rows if r["provider"] not in providers]
    keep = {(r["qa_id"], r["provider"], r["judge"]): r for r in old_rows
            if r["provider"] in providers and r["provider"] not in redo}

    rows = []

    def save():
        pd.DataFrame(rows_other + rows).to_csv(SCORES, index=False, encoding="utf-8")

    for p in providers:
        if judge_override:
            judges = [judge_override]
        elif selected and len(providers) >= 2:
            judges = [j for j in providers if j in available]
        else:
            judges = [pick_judge(p, providers, available)]
        answers = {r["qa_id"]: r for r in read_jsonl(e2e_file(p)) if not r.get("error")}
        for judge in judges:
            cfg = llm_client.provider_config(judge)
            client = llm_client.make_client(cfg)
            print(f"{p} cevapları -> hakem: {judge} ({cfg['model']})")
            for qid, r in answers.items():
                h = answer_hash(r["answer"])
                old_r = keep.get((qid, p, judge))
                # Cevap değişmediyse eski puan (ve elle yapılan düzeltme) korunur
                if old_r is not None and old_r.get("answer_hash") == h and not pd.isna(old_r.get("auto_score")):
                    rows.append(old_r)
                    continue
                try:
                    score, reason = judge_one(client, cfg["model"], cfg.get("extra", {}),
                                              qa.loc[qid, "question"], qa.loc[qid, "reference_answer"], r["answer"])
                except Exception as e:
                    print(f"  {qid}: hakem hatası, sonra tekrar çalıştırın ({str(e)[:100]})")
                    save()
                    return
                rows.append({"qa_id": qid, "provider": p, "judge": judge, "auto_score": score,
                             "final_score": score, "reason": reason, "answer_hash": h})
                print(f"  {qid}: {score}  {reason[:90]}")
                save()
    save()
    print(f"\nPuanlar: {SCORES.relative_to(ROOT)} - final_score sütununu kontrol edip gerekirse düzeltin.")


# --------------------------------------------------------------------------
# 5) Yüklenen PDF yolu
# --------------------------------------------------------------------------
def cmd_pdf_demo(pdf: str, question: str) -> None:
    import llm_client

    log = Logger()
    path = ROOT / pdf
    file_id = llm_client.save_upload(path.read_bytes(), path.name)
    assistant = llm_client.StudyAssistant()
    try:
        log(f"Yüklenen dosya: {pdf} -> file_id {file_id}\nSoru: {question}\n")
        for p in llm_client.available_providers():
            try:
                r = assistant.ask(question, provider=p, file_id=file_id, tag="pdf-demo")
            except Exception as e:
                log(f"[{p}] HATA: {e}\n")
                continue
            log(f"=== {llm_client.PROVIDERS[p]['label']} ({r['model']}) ===")
            log(f"Araç çağrıları: {' -> '.join(t['tool'] for t in r['tool_calls'])} | "
                f"{r['n_llm_calls']} LLM çağrısı | {r['seconds']} sn")
            for t in r["tool_calls"]:
                log(f"  {t['tool']}({json.dumps(t['args'], ensure_ascii=False)}) -> {t['summary']}")
            log(f"\n{r['answer']}\n")
    finally:
        assistant.close()
        (ROOT / "uploads" / file_id).unlink(missing_ok=True)
    log.save(RESULTS / "step13_pdf_demo.txt")


# --------------------------------------------------------------------------
# 6) Rapor
# --------------------------------------------------------------------------
def cmd_report() -> None:
    import llm_client

    log = Logger()
    qa = load_qa().set_index("qa_id")
    for f, title in [("step13_classification.txt", "SINIFLANDIRMA"), ("step13_retrieval.txt", "RETRIEVAL")]:
        if (RESULTS / f).exists():
            log(f"########## {title} ##########")
            log((RESULTS / f).read_text(encoding="utf-8"))
            log()

    scores = pd.read_csv(SCORES, encoding="utf-8") if SCORES.exists() else pd.DataFrame()
    log("########## UÇTAN UCA ##########")
    summary = []
    for p in (llm_client.selected_providers() or llm_client.PROVIDERS):
        runs = [r for r in read_jsonl(e2e_file(p)) if not r.get("error")]
        if not runs:
            continue
        runs = list({r["qa_id"]: r for r in runs}.values())       # her sorunun son çalıştırması
        d = pd.DataFrame(runs).set_index("qa_id")
        d["topic"] = qa.loc[d.index, "topic"]
        d["seq"] = d["tool_calls"].map(lambda c: [t["tool"] for t in c])
        d["n_doc_search"] = d["seq"].map(lambda s: s.count("doc_search"))
        d["first_topic_detect"] = d["seq"].map(lambda s: bool(s) and s[0] == "topic_detect")
        d["used_doc_search"] = d["n_doc_search"] > 0
        d["route_ok"] = d["detected_topic"] == d["topic"]

        def filt_ok(row):
            for t in row["tool_calls"]:
                if t["tool"] == "doc_search":
                    f = t["summary"].get("topic_filter")
                    return f == "none" or row["topic"] in (f if isinstance(f, list) else [f])
            return False
        d["first_filter_ok"] = d.apply(filt_ok, axis=1)
        acc = qa.loc[d.index, "acceptable"]
        d["retrieved_ok"] = [any(c in a for c in ids) for ids, a in zip(d["retrieved_chunk_ids"], acc)]
        d["tokens"] = d["usage"].map(lambda u: u["prompt_tokens"] + u["completion_tokens"])
        s = scores[scores.provider == p] if len(scores) else pd.DataFrame()
        judge_lines = []
        if len(s):
            # Nihai puan: hakemlerin ortalaması (tek hakem varsa onun puanı)
            d["score"] = s.groupby("qa_id")["final_score"].mean().reindex(d.index)
            for j, g in s.groupby("judge"):
                v = g["final_score"]
                judge_lines.append(f"  hakem {j}: ort {v.mean():.2f} (2: {(v == 2).sum()}, 1: {(v == 1).sum()}, "
                                   f"0: {(v == 0).sum()}, n={len(v)})")
        row = {
            "provider": p, "model": d["model"].iloc[0], "n": len(d),
            "avg_score": d["score"].mean() if "score" in d else np.nan,
            "score_2": int((d.get("score") == 2).sum()) if "score" in d else None,
            "score_mid": int(((d.get("score") > 0) & (d.get("score") < 2)).sum()) if "score" in d else None,
            "score_0": int((d.get("score") == 0).sum()) if "score" in d else None,
            "avg_tool_calls": d["n_tool_calls"].mean(), "avg_llm_calls": d["n_llm_calls"].mean(),
            "avg_doc_search": d["n_doc_search"].mean(),
            "pct_topic_detect_first": d["first_topic_detect"].mean(),
            "pct_used_doc_search": d["used_doc_search"].mean(),
            "pct_route_ok": d["route_ok"].mean(), "pct_first_filter_ok": d["first_filter_ok"].mean(),
            "pct_expected_chunk_retrieved": d["retrieved_ok"].mean(),
            "avg_tokens": d["tokens"].mean(), "avg_seconds": d["seconds"].mean(),
        }
        summary.append(row)
        label = llm_client.PROVIDERS[p]["label"]
        log(f"\n=== {label} ({row['model']}) - {row['n']} soru ===")
        if "score" in d:
            log(f"Ortalama puan (hakemlerin ortalaması): {row['avg_score']:.2f} / 2   (iki hakemden de 2: "
                f"{row['score_2']}, arada: {row['score_mid']}, iki hakemden de 0: {row['score_0']}, "
                f"puansız: {int(d['score'].isna().sum())})")
            for line in judge_lines:
                log(line)
            log("Konu bazında ortalama puan: " +
                ", ".join(f"{t} {g['score'].mean():.2f}" for t, g in d.groupby("topic")))
        log(f"Soru başına MCP araç çağrısı: ort {row['avg_tool_calls']:.2f} "
            f"(dağılım: {d['n_tool_calls'].value_counts().sort_index().to_dict()})")
        log(f"Soru başına LLM çağrısı: ort {row['avg_llm_calls']:.2f} | doc_search çağrısı: ort {row['avg_doc_search']:.2f}")
        log(f"İlk çağrı topic_detect: %{100 * row['pct_topic_detect_first']:.0f} | "
            f"doc_search kullanıldı: %{100 * row['pct_used_doc_search']:.0f}")
        log(f"topic_detect doğru konu: %{100 * row['pct_route_ok']:.0f} | "
            f"ilk aramanın filtresi doğru konuyu içeriyor: %{100 * row['pct_first_filter_ok']:.0f}")
        log(f"Beklenen parça (esnek) modelin getirdiği parçalar arasında: %{100 * row['pct_expected_chunk_retrieved']:.0f}")
        log(f"Ortalama token: {row['avg_tokens']:.0f} | ortalama süre: {row['avg_seconds']:.1f} sn")
        seqs = d["seq"].map(lambda s: " → ".join(s) or "(araç yok)").value_counts()
        log("Araç çağrısı dizileri: " + "; ".join(f"{k}: {v}" for k, v in seqs.items()))
        if "score" in d:
            bad = d[d["score"] < 1]
            if len(bad):
                log("Ortalama puanı 1'in altında kalan sorular: " + ", ".join(bad.index))
    if summary:
        pd.DataFrame(summary).to_csv(RESULTS / "step13_e2e_summary.csv", index=False, encoding="utf-8")
    if (RESULTS / "step13_pdf_demo.txt").exists():
        log("\n########## YÜKLENEN PDF YOLU ##########")
        log((RESULTS / "step13_pdf_demo.txt").read_text(encoding="utf-8"))
    log.save(RESULTS / "step13_report.txt")


def main() -> None:
    ap = argparse.ArgumentParser(description="StudyRoute değerlendirme")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("classification")
    sub.add_parser("retrieval")
    e = sub.add_parser("e2e")
    e.add_argument("--provider", required=True)
    e.add_argument("--limit", type=int, help="en fazla bu kadar soru çalıştır (deneme için)")
    e.add_argument("--sleep", type=float, default=0, help="sorular arası bekleme (sn)")
    j = sub.add_parser("judge")
    j.add_argument("--judge", help="hakem sağlayıcı (varsayılan: JUDGE_PREFERENCE)")
    j.add_argument("--redo", nargs="*", default=[], help="bu modellerin puanlarını silip yeniden puanla")
    pdf = sub.add_parser("pdf-demo")
    pdf.add_argument("--pdf", default="docs/deep_learning/backprop.pdf")
    pdf.add_argument("--question", default="Bu dosyada backpropagation için verilen üç adımlı recipe nedir?")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "classification":
        cmd_classification()
    elif a.cmd == "retrieval":
        cmd_retrieval()
    elif a.cmd == "e2e":
        cmd_e2e(a.provider, a.limit, a.sleep)
    elif a.cmd == "judge":
        cmd_judge(a.judge, a.redo)
    elif a.cmd == "pdf-demo":
        cmd_pdf_demo(a.pdf, a.question)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
