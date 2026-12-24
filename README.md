<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gorseller/harita-koyu.svg">
  <img src="gorseller/harita-acik.svg" width="100%" alt="StudyRoute hat haritası. Soru, topic_detect aktarmasında beş konu hattından birine yönlenir: derin öğrenme, makine öğrenmesi, NLP, optimizasyon, arama. Hattın durakları ders notu PDF'leridir. LLM bulunan parçalarla kaynaklı cevabı yazar. Yüklenen PDF ise file_read ekspres hattından doğrudan LLM'e gider.">
</picture>
</h1>

StudyRoute, yapay zekâ dersi için yazılmış bir çalışma asistanı. Sorunun konusunu eğittiğim sınıflandırıcı bulur, o konunun ders notlarında arama yapılır, seçtiğin LLM de cevabı **yalnızca bulunan parçalardan**, dosya ve sayfa göstererek yazar. Kendi PDF'ini yüklersen cevap o dosyadan gelir.

Haritadaki her durak gerçek bir ders notu: Stanford CS229 ve CS224N ile MIT'den 12 PDF, 334 sayfa, 488 parça.

## Bir sorunun yolculuğu

LLM araçları kendisi çağırır. Araçlar bir [MCP](https://modelcontextprotocol.io) sunucusunda durduğu için Gemini, GPT ve Claude aynı üç aracı kullanır; model değişince araçlar değişmez.

| Araç | Ne yapar | Kod |
|:--|:--|:--|
| `topic_detect` | Soruyu beş konudan birine ayırır. Güven 0,65'in altındaysa LLM ilk iki konuda birden arar. | [`ml_model.py`](ml_model.py) |
| `doc_search` | ChromaDB'de konu filtresiyle en yakın parçaları getirir. Türkçe soru, İngilizce notla eşleşebilir. | [`rag_pipeline.py`](rag_pipeline.py) |
| `file_read` | Yüklenen PDF'i okur; uzun dosyada soruyla ilgili sayfaları seçer. | [`mcp_server.py`](mcp_server.py) |

İlk turda araç çağrısı zorunlu. Değerlendirme sırasında GPT-4.1 iki soruda araç kullanmadan cevap verip kaynak uydurduğu için bu kuralı ekledim.

## Modeli nasıl seçtim

Üç metin temsilini beş sınıflandırıcıyla eşleştirip 1000 Türkçe soruyla 15 deney yaptım. "X nedir?" ve "X nasıl çalışır?" gibi yakın kopyalar hep aynı fold'da kaldı; yoksa puan olduğundan iyi görünüyordu.[^sizinti]

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gorseller/deneyler-koyu.svg">
  <img src="gorseller/deneyler-acik.svg" width="100%" alt="15 deneyin çapraz doğrulama ve test Macro-F1 puanları. En yüksek üç puan TF-IDF ile MLP, lojistik regresyon ve SVM'de. Seçilen model TF-IDF ve lojistik regresyon: çapraz doğrulama 0,578, test 0,620.">
</picture>

MLP çapraz doğrulamada biraz öndeydi ama lojistik regresyon bir standart hata sınırının içindeydi ve yaklaşık 90 kat hızlı eğitiliyordu. Test setine bakmadan onu seçtim. Testte ikisi neredeyse eşit çıktı: 0,620 ve 0,621.

## Hangi sorular yanlış hatta biniyor

Beş sınıfta rastgele tahmin 0,20 doğruluk verirdi; model 250 yeni soruda 0,616'ya ulaşıyor. Şeritler soruları gösteriyor, soluk olanlar yanlış yönlenenler. Makine öğrenmesi hattı, diğer konulardan en çok soru çeken hat.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gorseller/aktarma-koyu.svg">
  <img src="gorseller/aktarma-acik.svg" width="100%" alt="250 test sorusunun gerçek konudan tahmin edilen konuya akışı. Doğru yönlenenler: derin öğrenme 32, makine öğrenmesi 30, NLP 22, optimizasyon 33, arama 37. En sık hata, 15 NLP sorusunun makine öğrenmesine gitmesi.">
</picture>

Aynı matrisi [üç boyutlu olarak elinle çevirebilirsin](gorseller/karisiklik.stl); GitHub bu dosyayı tarayıcıda açar.

## Projenin en öğretici sonucu

Konu filtresi, konu doğruysa aramaya az da olsa yardım ediyor. Konu yanlışsa doğru parçayı tamamen dışarıda bırakıyor. Aşağıda 55 değerlendirme sorusunun her biri bir nokta:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gorseller/bilet-koyu.svg">
  <img src="gorseller/bilet-acik.svg" width="100%" alt="Aranan parçanın ilk beşte bulunduğu soru sayısı. Doğru konu elle verilince 55'te 49, filtresiz 48, şüphede ilk iki konuyla 40, yalnızca tahmin edilen konuyla 36.">
</picture>

Bu soru setinde filtresiz arama, sınıflandırıcıya bağlı filtreden daha iyi sonuç verdi. Uçtan uca akışta kaybın büyük bölümü geri geliyor; LLM sorguyu İngilizceye çeviriyor ve bulamazsa ikinci kez arayabiliyor:

| | GPT-4.1 | Claude Sonnet 5.5 |
|:--|--:|--:|
| Ortalama cevap puanı (en fazla 2) | 1,81 | 1,91 |
| Beklenen parçaya ulaşma | %82 | %87 |
| Soru başına araç çağrısı | 2,11 | 2,16 |
| Soru başına token | 3.469 | 6.145 |
| Soru başına süre | 5,3 sn | 8,2 sn |

Puanları, cevapları üreten iki model hakem olarak verdi; her cevabı ikisi de puanladı.[^hakem] Raporların tamamı [`results/`](results) klasöründe.

## Çalıştır

Windows'ta, Python 3.13 ile geliştirildi.

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
python download_docs.py
python rag_pipeline.py index
streamlit run app.py
```

`.env` dosyasına en az bir API anahtarı yaz: Gemini, Groq, Abacus RouteLLM, Anthropic, OpenAI veya xAI. `STUDYROUTE_PROVIDERS` satırında kullanacağın sağlayıcıları bırak ya da satırı boşalt. İlk indekslemede yaklaşık 470 MB'lık embedding modeli iner. Sonraki açılışlarda `StudyRoute.bat` dosyasına çift tıklaman yeterli.

Eğitilmiş sınıflandırıcı depoda hazır. Arayüzü açmadan denemek için:

```bat
python ml_model.py predict "Uniform cost search ne zaman optimaldir?"
```

Bütün deneyleri baştan üretmek için gereken komutlar [ADIMLAR.md](ADIMLAR.md) içinde.

## Depoda olmayanlar

Ders notu PDF'leri ve onlardan çıkarılan metinler üniversitelere ait olduğu için depoda yok; `download_docs.py` onları kendi kaynaklarından indirir. Eğitim sorularını dersin hocası verdi; 250 soruluk test setini ve 55 soruluk değerlendirme setini bu proje için hazırladım.

Bu sayfadaki görselleri [`gorseller/ciz.py`](gorseller/ciz.py) doğrudan sonuç dosyalarından çiziyor. Yazı tipi, yol tabelaları için tasarlanmış Highway Gothic'ten esinlenen [Overpass](https://github.com/RedHatOfficial/Overpass).

[^sizinti]: Gruplama olmadan aynı model 0,606, gruplamayla 0,578 Macro-F1 alıyor. Aradaki fark, eğitim ve doğrulamaya dağılan yakın kopyalardan geliyor.
[^hakem]: Claude'un hakem olarak verdiği ortalamalar GPT cevaplarına 1,69, Claude cevaplarına 1,89; GPT ikisine de 1,93 verdi. Soru sayısı 55 olduğu için aradaki küçük farklar kesin bir sıralama sayılmamalı.
