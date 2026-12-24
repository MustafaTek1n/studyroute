# StudyRoute – Topic-Aware AI Study Assistant

AI Project 2 (konu sınıflandırma) + AI Project 3 (tam versiyon: MCP + Claude + GPT-4).

## Kurulum (Windows)

Proje klasöründe PowerShell veya Komut İstemi açın:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## API anahtarları

`.env.example` dosyasını `.env` adıyla kopyalayıp Gemini ve Abacus RouteLLM anahtarlarını (GPT ve Claude için tek anahtar) ve model adlarını yazın. Groq isteğe bağlıdır:

```bat
copy .env.example .env
notepad .env
```

## Klasör yapısı

```
studyroute/
├── data/
│   ├── raw/ai_konu_dataset.csv     # hocanın verdiği ham veri (dokunulmaz)
│   ├── ai_topic_dataset.csv        # hazırlanmış veri: question, topic, group_id
│   ├── test_set.csv                # bağımsız test seti: 250 özgün soru (Adım 4)
│   └── qa_set.csv                  # QA seti: ders notlarından 55 soru + beklenen chunk ID (Adım 12)
├── docs/                           # ders notu PDF'leri (Adım 7)
│   ├── deep_learning/
│   ├── machine_learning/
│   ├── optimization/
│   ├── search_algorithms/
│   └── nlp/
├── models/                         # kaydedilen konu sınıflandırıcısı (Adım 6)
├── results/                        # tüm adımların çıktı ve raporları
├── data_prep.py                    # Adım 1
├── features.py                     # Adım 2: TF-IDF, Word2Vec, Sentence-BERT
├── step2_features_demo.py          # Adım 2: temsil kontrolü
├── ml_model.py                     # Adım 3+: sınıflandırıcıları eğitir ve karşılaştırır
├── step4_check_test_set.py         # Adım 4: test setinin kopya/paraphrase kontrolü
├── download_docs.py                # Adım 7: ders notu PDF'lerini indirir ve kontrol eder
├── rag_pipeline.py                 # Adım 8: parçalama, embedding, ChromaDB, konu filtreli arama
├── chroma_db/                      # ChromaDB indeksi (rag_pipeline.py index ile üretilir)
├── mcp_server.py                   # Adım 9: MCP sunucusu (topic_detect, doc_search, file_read)
├── test_mcp_server.py              # Adım 9: MCP sunucusunu gerçek bir MCP istemcisiyle test eder
├── step12_check_qa.py              # Adım 12: QA setinin kontrolü
├── evaluate.py                     # Adım 13: sınıflandırma, retrieval ve uçtan uca değerlendirme
├── app.py                          # Adım 11: Streamlit arayüzü (streamlit run app.py)
├── .streamlit/config.toml          # arayüz ayarları
├── llm_client.py                   # Adım 10: Gemini, GPT ve Claude (Abacus RouteLLM), isteğe bağlı Groq <-> MCP araç döngüsü
├── .env.example                    # API anahtarı şablonu (.env olarak kopyalanır)
├── uploads/                        # Streamlit'te yüklenen PDF'ler (file_read buradan okur)
├── logs/mcp_calls.jsonl            # her MCP araç çağrısının kaydı
├── logs/llm_runs.jsonl             # her sorunun LLM, araç çağrıları, token ve süre kaydı
├── requirements.txt
└── .env.example
```

## Adımlar

| Adım | Komut | Çıktı |
|---|---|---|
| 1. Veri hazırlığı | `python data_prep.py` | `data/ai_topic_dataset.csv`, `results/step1_data_report.txt` |
| 2. Metin temsilleri | `python step2_features_demo.py` | `results/step2_features_report.txt`, `data/cache/` (SBERT önbelleği) |
| 3. 15 deney (CV) | `python ml_model.py cv` | `data/folds.csv`, `results/step3_*` |
| 4. Test seti kontrolü | `python step4_check_test_set.py` | `results/step4_test_set_check.txt`, `results/step4_test_similarity.csv` |
| 5. Test değerlendirmesi (tek sefer) | `python ml_model.py test` | `results/step5_*` |
| 6. Son modeli kaydet | `python ml_model.py train-final` | `models/topic_classifier.joblib`, `models/topic_classifier.json`, `results/step6_*` |
| 7. Ders notu PDF'leri | `python download_docs.py` | `docs/<konu>/*.pdf`, `results/step7_docs_report.txt` |
| 8. RAG indeksi | `python rag_pipeline.py index` | `chroma_db/`, `data/chunks.csv`, `results/step8_index_report.txt` |
| 9. MCP sunucusu testi | `python test_mcp_server.py` | `results/step9_mcp_test.txt`, `logs/mcp_calls.jsonl` |
| 11. Uygulamayı başlat | `streamlit run app.py` | tarayıcıda http://localhost:8501 |
| 10. LLM bağlantı kontrolü | `python llm_client.py check` | her sağlayıcı için bağlantı durumu |
| Soru sor (komut satırı) | `python llm_client.py ask "soru" --provider gemini` | cevap + araç çağrıları |
| Arama | `python rag_pipeline.py search "soru" --topic nlp` | sıralı parçalar |
| 12. QA seti kontrolü | `python step12_check_qa.py` | `results/step12_qa_check.txt` |
| 13a. Sınıflandırma (QA) | `python evaluate.py classification` | `results/step13_classification.*` |
| 13b. Retrieval | `python evaluate.py retrieval` | `results/step13_retrieval*` |
| 13c. Uçtan uca | `python evaluate.py e2e --provider gemini`, `--provider abacus_gpt`, `--provider abacus_claude` | `results/step13_e2e_*.jsonl` (kaldığı yerden devam eder) |
| 13d. PDF yolu | `python evaluate.py pdf-demo` | `results/step13_pdf_demo.txt` |
| 13e. Puanlama | `python evaluate.py judge` (`--redo gemini`: o modeli yeniden puanla) | `results/step13_scores.csv` (final_score elle kontrol edilir) |
| 13f. Rapor | `python evaluate.py report` | `results/step13_report.txt` |
| Tek soru tahmini | `python ml_model.py predict "soru"` | konu, güven skoru, alternatifler |

Not: İlk `rag_pipeline.py index` çalıştırmasında embedding modeli (`intfloat/multilingual-e5-small`, ~470 MB) indirilir.

Not: İlk çalıştırmada Sentence-BERT modeli (`paraphrase-multilingual-MiniLM-L12-v2`, ~470 MB) Hugging Face'ten indirilir.
