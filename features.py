"""
Adım 2 - Soruları sayıya çevirme (3 metin temsili)
===================================================
Bu dosya üç "featurizer" (metni vektöre çeviren sınıf) tanımlar. Hepsi scikit-learn
uyumludur (fit / transform). Bu sayede Adım 3'te bir sınıflandırıcıyla birlikte
Pipeline içine konur ve her fold'da SADECE eğitim kısmına fit edilir (veri sızıntısı olmaz).

  1. TF-IDF          -> build_tfidf()           kelime + karakter n-gram, seyrek (sparse) vektör
  2. Word2Vec (ort.)  -> Word2VecFeaturizer      eğitim sorularıyla eğitilen kelime vektörlerinin ortalaması
  3. Sentence-BERT    -> SBERTFeaturizer         hazır, çok dilli (Türkçe destekli) cümle modeli

get_featurizer(name) ile isme göre seçilir: "tfidf", "w2v", "sbert".
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "cache"

SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def tr_lower(text: str) -> str:
    """Türkçeye uygun küçük harf: 'I' -> 'ı', 'İ' -> 'i' (Python'un lower()'ı bunu bilmez)."""
    return text.translate(_TR_LOWER).lower()


def tokenize(text: str) -> list[str]:
    """Basit kelime bölücü: küçük harf + harf/rakam dizileri. 'Açıkla' eki atılır."""
    tokens = re.findall(r"\w+", tr_lower(text))
    return [t for t in tokens if t != "açıkla"]


# Soru kalıbı kelimeleri: konuyla ilgili bilgi taşımazlar ama neredeyse her soruda geçerler
# ("nedir" 1000 sorunun 787'sinde var). Word2Vec ortalamasında bunlar baskın çıkıp
# farklı konudaki soruları birbirine benzetir, bu yüzden ortalamaya katılmazlar.
# (TF-IDF'te gerek yok: IDF ağırlığı bu sık kelimeleri zaten bastırır.)
QUESTION_WORDS = {
    "nedir", "nelerdir", "nasıl", "neden", "ne", "hangi", "mi", "mı", "midir", "mıdır",
    "çalışır", "yapılır", "kullanılır", "hesaplanır", "uygulanır", "seçilir", "önlenir",
    "önemlidir", "faydalıdır", "işe", "yarar", "olur", "demektir", "zaman", "alınır",
    "ve", "ile", "için", "arasındaki", "fark", "farkı", "bir",
}


def clean_join(text: str) -> str:
    """tokenize() sonucunu tekrar metne çevirir (karakter n-gram için).
    lambda yerine adlı fonksiyon: Adım 6'da model joblib ile kaydedilebilsin diye."""
    return " ".join(tokenize(text))


# ----------------------------------------------------------------------------
# 1) TF-IDF
# ----------------------------------------------------------------------------
def build_tfidf() -> FeatureUnion:
    """
    İki TF-IDF'in birleşimi:
      - kelime 1-2 gram: "gradient descent", "nasıl çalışır" gibi ifadeleri yakalar
      - karakter 2-5 gram (kelime sınırı içinde): Türkçe eklere dayanıklıdır;
        "regresyon", "regresyonu", "regresyonun" ortak parçaları paylaşır.
    sublinear_tf: tekrar eden kelimenin etkisini log ile yumuşatır.
    """
    word = TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
        sublinear_tf=True, min_df=1,
    )
    char = TfidfVectorizer(
        preprocessor=clean_join, analyzer="char_wb",
        ngram_range=(2, 5), sublinear_tf=True, min_df=2,
    )
    return FeatureUnion([("word", word), ("char", char)])


# ----------------------------------------------------------------------------
# 2) Word2Vec (ortalama havuzlama)
# ----------------------------------------------------------------------------
class Word2VecFeaturizer(BaseEstimator, TransformerMixin):
    """
    fit(): Word2Vec'i YALNIZCA verilen (eğitim) sorularıyla eğitir.
    transform(): her sorudaki kelimelerin vektörlerinin ortalamasını alır.
                 Modelin hiç görmediği kelimeler atlanır; hiç bilinen kelime yoksa sıfır vektör.
    sg=1 (skip-gram): az veride CBOW'dan daha iyi kelime vektörü verir.
    drop_question_words=True: ortalamadan "nedir", "nasıl" gibi kalıp kelimeleri çıkarır.
    """

    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 1,
                 epochs: int = 100, sg: int = 1, seed: int = 42,
                 drop_question_words: bool = True):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.sg = sg
        self.seed = seed
        self.drop_question_words = drop_question_words

    def _content_tokens(self, text: str) -> list[str]:
        toks = tokenize(text)
        if self.drop_question_words:
            kept = [t for t in toks if t not in QUESTION_WORDS]
            return kept or toks  # sadece kalıp kelimesi varsa hepsini kullan
        return toks

    def fit(self, X, y=None):
        from gensim.models import Word2Vec

        # Model tüm kelimelerle eğitilir (bağlam için), ortalamada kalıp kelimeler atlanır.
        sentences = [tokenize(t) for t in X]
        self.model_ = Word2Vec(
            sentences=sentences, vector_size=self.vector_size, window=self.window,
            min_count=self.min_count, sg=self.sg, epochs=self.epochs,
            seed=self.seed, workers=1,  # workers=1 -> sonuçlar her çalıştırmada aynı
        )
        return self

    def transform(self, X):
        kv = self.model_.wv
        out = np.zeros((len(X), self.vector_size), dtype=np.float32)
        for i, text in enumerate(X):
            vecs = [kv[w] for w in self._content_tokens(text) if w in kv]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out

    def oov_rate(self, X) -> float:
        """Görülmemiş kelime oranı (rapor için)."""
        toks = [w for t in X for w in self._content_tokens(t)]
        return sum(w not in self.model_.wv for w in toks) / max(len(toks), 1)


# ----------------------------------------------------------------------------
# 3) Sentence-BERT
# ----------------------------------------------------------------------------
class SBERTFeaturizer(BaseEstimator, TransformerMixin):
    """
    Hazır eğitilmiş, çok dilli bir cümle modeli. Bizim verimizle EĞİTİLMEZ (fit hiçbir şey
    öğrenmez), bu yüzden veri sızıntısı riski yoktur.
    Aynı cümleyi 15 deneyde tekrar tekrar kodlamamak için embedding'ler diske önbelleklenir
    (data/cache/). Önbellek anahtarı = model adı + metin.
    """

    def __init__(self, model_name: str = SBERT_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    _model = None  # sınıf düzeyinde: model bir kez yüklenir

    @classmethod
    def _get_model(cls, name: str):
        if cls._model is None or getattr(cls._model, "_sr_name", None) != name:
            from sentence_transformers import SentenceTransformer

            cls._model = SentenceTransformer(name, device="cpu")
            cls._model._sr_name = name
        return cls._model

    def _cache_path(self) -> Path:
        tag = hashlib.md5(self.model_name.encode()).hexdigest()[:8]
        return CACHE_DIR / f"sbert_{tag}.npz"

    def _load_cache(self) -> dict[str, np.ndarray]:
        p = self._cache_path()
        if not p.exists():
            return {}
        d = np.load(p, allow_pickle=False)
        return dict(zip(d["texts"].tolist(), d["vecs"]))

    def _save_cache(self, cache: dict[str, np.ndarray]) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        texts = list(cache)
        np.savez(self._cache_path(), texts=np.array(texts), vecs=np.stack([cache[t] for t in texts]))

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = list(X)
        cache = self._load_cache()
        missing = sorted({t for t in X if t not in cache})
        if missing:
            model = self._get_model(self.model_name)
            vecs = model.encode(missing, batch_size=self.batch_size,
                                normalize_embeddings=True, show_progress_bar=len(missing) > 100)
            cache.update(zip(missing, np.asarray(vecs, dtype=np.float32)))
            self._save_cache(cache)
        return np.stack([cache[t] for t in X])


# ----------------------------------------------------------------------------
REPRESENTATIONS = ("tfidf", "w2v", "sbert")


def get_featurizer(name: str):
    if name == "tfidf":
        return build_tfidf()
    if name == "w2v":
        return Word2VecFeaturizer()
    if name == "sbert":
        return SBERTFeaturizer()
    raise ValueError(f"Bilinmeyen temsil: {name}. Seçenekler: {REPRESENTATIONS}")
