"""
ml_model.py - Konu sınıflandırıcılarını eğitir, karşılaştırır ve çalıştırır
============================================================================
Adım 3:  python ml_model.py cv
    5 sınıflandırıcı x 3 temsil = 15 deney.
    Strateji: Stratified Group 5-Fold çapraz doğrulama
      - Stratified: her fold'da 5 konu eşit oranda
      - Group: aynı kavramı soran yakın kopyalar (group_id) hep aynı fold'da
      - Fold'lar bir kez üretilir ve data/folds.csv'ye kaydedilir -> 15 deneyin hepsi AYNI bölünmeyi kullanır
    Sızıntı yok: her fold'da temsil (TF-IDF sözlüğü, Word2Vec) SADECE o fold'un eğitim kısmına fit edilir.
    Her model için küçük bir hiperparametre ızgarası denenir; Macro-F1'i en yüksek olan seçilir.

Adım 5:  python ml_model.py test
    Test setinin TEK kullanımı. 15 kombinasyonun her biri, Adım 3'te seçilen ayarlarla
    1000 sorunun tamamında eğitilir ve 250 soruluk bağımsız test setinde değerlendirilir.
    Sonuçlar zaten varsa çalışmaz (test setini tekrar tekrar kullanmamak için); --force ile zorlanabilir.

Adım 6:  python ml_model.py train-final
    Seçilen modeli (TF-IDF + Logistic Regression) 1000 sorunun tamamıyla eğitip
    models/topic_classifier.joblib dosyasına kaydeder. Güven skoru eşiğini, test setini
    KULLANMADAN, Adım 3 fold'larındaki fold-dışı (out-of-fold) tahminlerden belirler.
         python ml_model.py predict "Backpropagation neden zincir kuralını kullanır?"
    Kaydedilmiş modelle tek bir soruyu sınıflandırır (Proje 3'teki topic_detect aracı
    predict_topic() fonksiyonunu kullanır).

Adım 3 çıktıları:
    data/folds.csv                 her sorunun fold numarası
    results/step3_cv_all.csv       denenen her ayarın sonucu (fold bazında ortalama ve std)
    results/step3_cv_best.csv      15 kombinasyonun en iyi ayarı ve skoru
    results/step3_best_params.json Adım 5-6'da kullanılacak en iyi ayarlar
    results/step3_cv_heatmap.png   15 deneyin Macro-F1 ısı haritası
    results/step3_cv_report.txt    özet
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.exceptions import ConvergenceWarning

from features import REPRESENTATIONS, get_featurizer

# MLP, 800 kısa soruyu neredeyse ezberleyebildiği için eğitim kaybı 200 turda da azalmaya
# devam eder ve "converged değil" uyarısı verir. Doğrulama skoru bu noktada zaten
# sabitlendiğinden (Adım 3 raporu) uyarı ekranı doldurmasın diye gizlenir.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ai_topic_dataset.csv"
FOLDS = ROOT / "data" / "folds.csv"
RESULTS = ROOT / "results"

TEST = ROOT / "data" / "test_set.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "topic_classifier.joblib"
MODEL_META = MODEL_DIR / "topic_classifier.json"

N_FOLDS = 5
SEED = 42

# Adım 3'te, test setini görmeden önce seçilen model (bir standart hata kuralı).
SELECTED = ("tfidf", "logreg")

# --------------------------------------------------------------------------
# 5 sınıflandırıcı ve denenecek hiperparametreler
# --------------------------------------------------------------------------
MODELS = {
    "logreg": (
        LogisticRegression(max_iter=3000, random_state=SEED),
        {"C": [0.1, 1, 10]},
    ),
    "svm": (
        SVC(random_state=SEED),
        {"kernel": ["linear", "rbf"], "C": [0.1, 1, 10]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        {"max_features": ["sqrt", "log2"], "min_samples_leaf": [1, 2]},
    ),
    "knn": (
        KNeighborsClassifier(metric="cosine", weights="distance"),
        {"n_neighbors": [1, 3, 5, 9]},
    ),
    "mlp": (
        # 128 nöronlu tek gizli katman, 200 tur: 256/400'e göre ~8 kat hızlı, Macro-F1 farkı ~0.003
        MLPClassifier(hidden_layer_sizes=(128,), max_iter=200, random_state=SEED),
        {"alpha": [1e-4, 1e-2, 1e-1]},
    ),
}
MODEL_NAMES = {
    "logreg": "Logistic Regression", "svm": "SVM", "random_forest": "Random Forest",
    "knn": "k-NN", "mlp": "MLP",
}
REP_NAMES = {"tfidf": "TF-IDF", "w2v": "Word2Vec", "sbert": "Sentence-BERT"}

# Yoğun (dense) temsillerde ölçeklemeye duyarlı modellerin önüne StandardScaler konur.
# (Seyrek TF-IDF zaten normalize; RF ölçekten etkilenmez; k-NN kosinüs kullanır.)
SCALE_FOR = {"logreg", "svm", "mlp"}


def _sklearn_params(model: str, params: dict) -> dict:
    """scikit-learn 1.10+ LogisticRegression'da 'C' yerine 'alpha' (= 1/C) kullanılıyor.
    Raporda C olarak yazmaya devam ediyoruz; kurulu sürüm alpha istiyorsa çeviriyoruz."""
    if model == "logreg" and "C" in params and "alpha" in LogisticRegression().get_params():
        params = dict(params)
        params["alpha"] = 1.0 / params.pop("C")
    return params


def build_classifier(model: str, rep: str, params: dict):
    base, _ = MODELS[model]
    clf = clone(base).set_params(**_sklearn_params(model, params))
    if rep != "tfidf" and model in SCALE_FOR:
        return make_pipeline(StandardScaler(), clf)
    return clf


def param_grid(model: str) -> list[dict]:
    grid = MODELS[model][1]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


# --------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA, encoding="utf-8")


def make_folds(df: pd.DataFrame) -> np.ndarray:
    """Fold'ları bir kez üretir ve kaydeder; dosya varsa aynısını okur."""
    if FOLDS.exists():
        saved = pd.read_csv(FOLDS, encoding="utf-8")
        if len(saved) == len(df) and (saved["question"] == df["question"]).all():
            return saved["fold"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.empty(len(df), dtype=int)
    for k, (_, va) in enumerate(cv.split(df, df["topic"], groups=df["group_id"])):
        fold[va] = k
    pd.DataFrame({"question": df["question"], "topic": df["topic"],
                  "group_id": df["group_id"], "fold": fold}).to_csv(FOLDS, index=False, encoding="utf-8")
    return fold


def fold_features(df: pd.DataFrame, fold: np.ndarray, rep: str):
    """Her fold için temsili SADECE eğitim kısmına fit eder; (Xtr, ytr, Xva, yva) listesi döner."""
    X = df["question"].tolist()
    y = df["topic"].to_numpy()
    out = []
    for k in range(N_FOLDS):
        tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
        feat = get_featurizer(rep)
        feat.fit([X[i] for i in tr])
        out.append((feat.transform([X[i] for i in tr]), y[tr],
                    feat.transform([X[i] for i in va]), y[va]))
    return out


def run_cv() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_data()
    fold = make_folds(df)
    lines = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    # Kontroller: fold başına soru ve konu dağılımı, grup sızıntısı
    log(f"Strateji: Stratified Group {N_FOLDS}-Fold (seed={SEED})")
    dist = pd.crosstab(fold, df["topic"])
    dist.index = [f"fold {k}" for k in dist.index]
    log("Fold başına konu dağılımı:\n" + dist.to_string())
    leaks = df.assign(fold=fold).groupby("group_id")["fold"].nunique().gt(1).sum()
    log(f"Birden fazla fold'a dağılmış grup: {leaks}")
    n_conflict = int(df["question"].duplicated().sum())
    log(f"Aynı metin/farklı etiket nedeniyle ulaşılabilir en yüksek doğruluk: "
        f"%{100 * (len(df) - n_conflict) / len(df):.1f}\n")

    rows = []
    t_all = time.perf_counter()
    for rep in REPRESENTATIONS:
        t0 = time.perf_counter()
        folds = fold_features(df, fold, rep)
        log(f"[{REP_NAMES[rep]}] temsiller hazır ({time.perf_counter() - t0:.1f} sn)")
        for model in MODELS:
            for params in param_grid(model):
                t1 = time.perf_counter()
                accs, f1s = [], []
                for Xtr, ytr, Xva, yva in folds:
                    clf = build_classifier(model, rep, params).fit(Xtr, ytr)
                    pred = clf.predict(Xva)
                    accs.append(accuracy_score(yva, pred))
                    f1s.append(f1_score(yva, pred, average="macro"))
                rows.append({
                    "representation": rep, "model": model, "params": json.dumps(params),
                    "acc_mean": np.mean(accs), "acc_std": np.std(accs),
                    "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
                    "seconds": time.perf_counter() - t1,
                })
            best = max((r for r in rows if r["representation"] == rep and r["model"] == model),
                       key=lambda r: r["f1_mean"])
            log(f"   {MODEL_NAMES[model]:<20} Macro-F1 {best['f1_mean']:.3f} ± {best['f1_std']:.3f}"
                f"   Acc {best['acc_mean']:.3f}   {best['params']}")

    all_df = pd.DataFrame(rows)
    all_df.to_csv(RESULTS / "step3_cv_all.csv", index=False, encoding="utf-8")

    best_df = (all_df.sort_values("f1_mean", ascending=False)
               .groupby(["representation", "model"], as_index=False).first()
               .sort_values("f1_mean", ascending=False))
    best_df.to_csv(RESULTS / "step3_cv_best.csv", index=False, encoding="utf-8")
    best_params = {f"{r.representation}|{r.model}": json.loads(r.params) for r in best_df.itertuples()}
    (RESULTS / "step3_best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    log(f"\nToplam süre: {time.perf_counter() - t_all:.0f} sn")
    log(f"Denenen ayar sayısı: {len(all_df)}  (15 kombinasyon x hiperparametre ızgarası)")

    pivot = best_df.pivot(index="model", columns="representation", values="f1_mean")
    pivot = pivot.loc[list(MODELS), list(REPRESENTATIONS)]
    pretty = pivot.rename(index=MODEL_NAMES, columns=REP_NAMES)
    log("\n=== 15 DENEY - Macro-F1 (5 fold ortalaması, en iyi ayar) ===")
    log(pretty.to_string(float_format=lambda v: f"{v:.3f}"))
    acc_piv = best_df.pivot(index="model", columns="representation", values="acc_mean")
    acc_piv = acc_piv.loc[list(MODELS), list(REPRESENTATIONS)].rename(index=MODEL_NAMES, columns=REP_NAMES)
    log("\n=== 15 DENEY - Accuracy ===")
    log(acc_piv.to_string(float_format=lambda v: f"{v:.3f}"))
    log("\nTemsil ortalaması (Macro-F1): " +
        ", ".join(f"{REP_NAMES[c]} {pivot[c].mean():.3f}" for c in pivot.columns))
    log("Model ortalaması (Macro-F1):  " +
        ", ".join(f"{MODEL_NAMES[i]} {pivot.loc[i].mean():.3f}" for i in pivot.index))
    top = best_df.iloc[0]
    log(f"\nEn iyi kombinasyon: {REP_NAMES[top.representation]} + {MODEL_NAMES[top.model]}  "
        f"Macro-F1 {top.f1_mean:.3f} ± {top.f1_std:.3f}  {top.params}")

    _leakage_check(df, log, json.loads(
        best_df.query("representation == 'tfidf' and model == 'logreg'").iloc[0].params))

    _heatmap(pretty)
    (RESULTS / "step3_cv_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nÇıktılar results/ klasörüne yazıldı.")


def _leakage_check(df: pd.DataFrame, log, params: dict) -> None:
    """Strateji gerekçesi için: aynı model (TF-IDF + LogReg) gruplamasız StratifiedKFold ile.
    Fark = yakın kopyaların aynı fold'da tutulmasaydı skorun ne kadar şişeceği."""
    from sklearn.model_selection import StratifiedKFold

    X = df["question"].tolist()
    y = df["topic"].to_numpy()
    f1s = []
    for tr, va in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y):
        feat = get_featurizer("tfidf").fit([X[i] for i in tr])
        clf = build_classifier("logreg", "tfidf", params)
        clf.fit(feat.transform([X[i] for i in tr]), y[tr])
        f1s.append(f1_score(y[va], clf.predict(feat.transform([X[i] for i in va])), average="macro"))
    log(f"\nSızıntı kontrolü (TF-IDF + Logistic Regression, {params}):")
    log(f"   Gruplamasız StratifiedKFold Macro-F1: {np.mean(f1s):.3f}  "
        f"(yakın kopyalar eğitim ve doğrulamaya dağılabiliyor -> iyimser skor)")


def _heatmap(pretty: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.6))
    im = ax.imshow(pretty.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pretty.shape[1]), [c.replace("Sentence-", "Sentence-\n") for c in pretty.columns])
    ax.set_yticks(range(pretty.shape[0]), pretty.index)
    for i in range(pretty.shape[0]):
        for j in range(pretty.shape[1]):
            v = pretty.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > 0.6 else "black", fontsize=11)
    ax.set_title("Macro-F1 (Stratified Group 5-Fold CV)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS / "step3_cv_heatmap.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Adım 5 - Test setinde değerlendirme
# --------------------------------------------------------------------------
def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST, encoding="utf-8")


def fit_combination(rep: str, model: str, params: dict, questions: list[str], labels):
    """Temsili ve sınıflandırıcıyı verilen sorularla eğitir; (featurizer, classifier) döner."""
    feat = get_featurizer(rep).fit(questions)
    clf = build_classifier(model, rep, params).fit(feat.transform(questions), labels)
    return feat, clf


def run_test(force: bool = False) -> None:
    from sklearn.metrics import classification_report, confusion_matrix

    out_csv = RESULTS / "step5_test_results.csv"
    if out_csv.exists() and not force:
        raise SystemExit(
            "Test seti zaten kullanıldı (results/step5_test_results.csv var).\n"
            "Doküman gereği model/ayar seçimi test setinden ÖNCE yapılır; sonuçları görüp "
            "tekrar çalıştırmak bu kuralı bozar. Yine de çalıştırmak için: python ml_model.py test --force")

    train, test = load_data(), load_test()
    best_params = json.loads((RESULTS / "step3_best_params.json").read_text(encoding="utf-8"))
    cv_best = pd.read_csv(RESULTS / "step3_cv_best.csv", encoding="utf-8")
    labels = sorted(train["topic"].unique())
    Xtr, ytr = train["question"].tolist(), train["topic"].to_numpy()
    Xte, yte = test["question"].tolist(), test["topic"].to_numpy()

    lines = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log(f"Eğitim: {len(train)} soru (tamamı) | Test: {len(test)} soru")
    log(f"Seçilen model (Adım 3'te belirlendi): {REP_NAMES[SELECTED[0]]} + {MODEL_NAMES[SELECTED[1]]}\n")

    rows, cms, preds = [], {}, {}
    for rep in REPRESENTATIONS:
        for model in MODELS:
            params = best_params[f"{rep}|{model}"]
            t0 = time.perf_counter()
            feat, clf = fit_combination(rep, model, params, Xtr, ytr)
            pred = clf.predict(feat.transform(Xte))
            acc = accuracy_score(yte, pred)
            f1 = f1_score(yte, pred, average="macro")
            cv_f1 = cv_best.query("representation == @rep and model == @model")["f1_mean"].iloc[0]
            cms[(rep, model)] = confusion_matrix(yte, pred, labels=labels)
            preds[(rep, model)] = pred
            rows.append({"representation": rep, "model": model, "params": json.dumps(params),
                         "test_accuracy": acc, "test_macro_f1": f1, "cv_macro_f1": cv_f1,
                         "seconds": time.perf_counter() - t0})
            log(f"{REP_NAMES[rep]:<14} {MODEL_NAMES[model]:<20} Test Acc {acc:.3f}  "
                f"Test Macro-F1 {f1:.3f}  (CV {cv_f1:.3f})")
            if (rep, model) == SELECTED:
                selected_feat, selected_clf = feat, clf

    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False, encoding="utf-8")

    # 15 confusion matrix: tek CSV (uzun format) + tek resim
    cm_rows = []
    for (rep, model), cm in cms.items():
        for i, t in enumerate(labels):
            for j, p_ in enumerate(labels):
                cm_rows.append({"representation": rep, "model": model, "true": t, "pred": p_, "count": int(cm[i, j])})
    pd.DataFrame(cm_rows).to_csv(RESULTS / "step5_confusion_matrices.csv", index=False, encoding="utf-8")
    _plot_all_cms(cms, labels, res)

    # Tablolar
    for col, title in [("test_macro_f1", "Macro-F1"), ("test_accuracy", "Accuracy")]:
        piv = res.pivot(index="model", columns="representation", values=col)
        piv = piv.loc[list(MODELS), list(REPRESENTATIONS)].rename(index=MODEL_NAMES, columns=REP_NAMES)
        log(f"\n=== TEST - {title} ===")
        log(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    piv = res.pivot(index="model", columns="representation", values="test_macro_f1")
    log("\nTemsil ortalaması (Test Macro-F1): " +
        ", ".join(f"{REP_NAMES[c]} {piv[c].mean():.3f}" for c in REPRESENTATIONS))
    log("Model ortalaması (Test Macro-F1):  " +
        ", ".join(f"{MODEL_NAMES[m]} {piv.loc[m].mean():.3f}" for m in MODELS))
    top = res.sort_values("test_macro_f1", ascending=False).iloc[0]
    log(f"Testte en yüksek: {REP_NAMES[top.representation]} + {MODEL_NAMES[top.model]} "
        f"Macro-F1 {top.test_macro_f1:.3f}")
    diff = (res["test_macro_f1"] - res["cv_macro_f1"])
    log(f"Test - CV farkı (Macro-F1): ortalama {diff.mean():+.3f}, en düşük {diff.min():+.3f}, en yüksek {diff.max():+.3f}")
    rank_cv = res["cv_macro_f1"].rank(ascending=False)
    rank_te = res["test_macro_f1"].rank(ascending=False)
    log(f"CV sıralaması ile test sıralaması arasındaki Spearman korelasyonu: "
        f"{np.corrcoef(rank_cv, rank_te)[0, 1]:.2f}")

    # Seçilen model: sınıf bazında metrikler, confusion matrix, hatalar, etkili kelimeler
    rep, model = SELECTED
    pred = preds[SELECTED]
    log(f"\n=== SEÇİLEN MODEL: {REP_NAMES[rep]} + {MODEL_NAMES[model]} ===")
    sel = res.query("representation == @rep and model == @model").iloc[0]
    log(f"Test Accuracy {sel.test_accuracy:.3f} | Test Macro-F1 {sel.test_macro_f1:.3f} | CV Macro-F1 {sel.cv_macro_f1:.3f}")
    rep_dict = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    pd.DataFrame(rep_dict).T.to_csv(RESULTS / "step5_selected_per_class.csv", encoding="utf-8")
    log("\nSınıf bazında:")
    log(classification_report(yte, pred, labels=labels, digits=3, zero_division=0))
    cm = cms[SELECTED]
    log("Confusion matrix (satır = gerçek, sütun = tahmin):")
    log(pd.DataFrame(cm, index=labels, columns=labels).to_string())
    _plot_cm(cm, labels, f"{REP_NAMES[rep]} + {MODEL_NAMES[model]} (test)", RESULTS / "step5_selected_confusion.png")

    pairs = []
    for i, t in enumerate(labels):
        for j, p_ in enumerate(labels):
            if i != j and cm[i, j]:
                pairs.append((cm[i, j], t, p_))
    log("\nEn sık karışıklıklar (gerçek -> tahmin):")
    for n, t, p_ in sorted(pairs, reverse=True)[:6]:
        log(f"  {t:<18} -> {p_:<18} {n}")

    proba = selected_clf.predict_proba(selected_feat.transform(Xte))
    conf = proba.max(axis=1)
    errors = test.assign(predicted=pred, confidence=conf.round(3))
    errors = errors[errors["topic"] != errors["predicted"]].sort_values(["topic", "predicted"])
    errors.to_csv(RESULTS / "step5_selected_errors.csv", index=False, encoding="utf-8")
    correct = pred == yte
    log(f"\nGüven skoru (en yüksek olasılık): doğru tahminlerde ort {conf[correct].mean():.2f}, "
        f"yanlışlarda ort {conf[~correct].mean():.2f}")
    log(f"Hatalı tahmin sayısı: {len(errors)} (tamamı results/step5_selected_errors.csv)")

    if model == "logreg" and rep == "tfidf":
        names = selected_feat.get_feature_names_out()
        log("\nHer konu için en etkili 12 özellik (Logistic Regression katsayıları):")
        for k, cls in enumerate(selected_clf.classes_):
            top_idx = np.argsort(selected_clf.coef_[k])[::-1][:12]
            log(f"  {cls:<18} " + ", ".join(names[i].replace("word__", "").replace("char__", "c:") for i in top_idx))

    (RESULTS / "step5_test_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nÇıktılar results/ klasörüne yazıldı.")


def _plot_cm(cm, labels, title, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = [l.replace("_", "\n") for l in labels]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), short, fontsize=9)
    ax.set_yticks(range(len(labels)), short, fontsize=9)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_all_cms(cms, labels, res) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    abbr = {"deep_learning": "DL", "machine_learning": "ML", "nlp": "NLP",
            "optimization": "OPT", "search_algorithms": "SRCH"}
    short = [abbr.get(l, l) for l in labels]
    fig, axes = plt.subplots(len(MODELS), len(REPRESENTATIONS), figsize=(11, 17))
    for c, rep in enumerate(REPRESENTATIONS):
        for r, model in enumerate(MODELS):
            ax = axes[r, c]
            cm = cms[(rep, model)]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=50)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > 25 else "black")
            ax.set_xticks(range(len(labels)), short, fontsize=7)
            ax.set_yticks(range(len(labels)), short, fontsize=7)
            f1 = res.query("representation == @rep and model == @model")["test_macro_f1"].iloc[0]
            ax.set_title(f"{REP_NAMES[rep]} + {MODEL_NAMES[model]}\nMacro-F1 {f1:.3f}", fontsize=9)
    fig.supxlabel("Tahmin")
    fig.supylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(RESULTS / "step5_confusion_matrices.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Adım 6 - Seçilen modeli kaydetme ve kullanma
# --------------------------------------------------------------------------
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def _selected_pipeline(params: dict):
    from sklearn.pipeline import Pipeline

    rep, model = SELECTED
    return Pipeline([("features", get_featurizer(rep)), ("clf", build_classifier(model, rep, params))])


def _oof_confidence(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Adım 3 fold'larında fold-dışı tahmin: her soru, onu görmemiş bir modelle tahmin edilir."""
    fold = make_folds(df)
    X = df["question"].to_numpy()
    y = df["topic"].to_numpy()
    pred = np.empty(len(df), dtype=object)
    conf = np.zeros(len(df))
    for k in range(N_FOLDS):
        tr, va = fold != k, fold == k
        pipe = _selected_pipeline(params).fit(list(X[tr]), y[tr])
        proba = pipe.predict_proba(list(X[va]))
        pred[va] = pipe.classes_[proba.argmax(axis=1)]
        conf[va] = proba.max(axis=1)
    return pd.DataFrame({"question": X, "topic": y, "pred": pred, "confidence": conf})


def train_final() -> None:
    import joblib
    import sklearn

    rep, model = SELECTED
    best_params = json.loads((RESULTS / "step3_best_params.json").read_text(encoding="utf-8"))
    params = best_params[f"{rep}|{model}"]
    df = load_data()
    lines = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log(f"Model: {REP_NAMES[rep]} + {MODEL_NAMES[model]}  ayar: {params}")

    # 1) Güven eşiği: Adım 3 fold'larında fold-dışı tahminler (test seti kullanılmaz)
    oof = _oof_confidence(df, params)
    oof["correct"] = oof["pred"] == oof["topic"]
    log(f"\nFold-dışı (CV) doğruluk: {oof.correct.mean():.3f}")
    log(f"Ortalama güven: doğru {oof.confidence[oof.correct].mean():.2f} | "
        f"yanlış {oof.confidence[~oof.correct].mean():.2f}")
    log("\nGüven eşiği analizi (CV fold-dışı tahminler; eşiğin altı = 'düşük güven'):")
    log(f"{'eşik':>5} {'üstte kalan':>12} {'üstte doğr.':>12} {'altta doğr.':>12} "
        f"{'yakalanan hata':>15} {'kaybedilen doğru':>17} {'J':>6}")
    wrong, right = ~oof.correct, oof.correct
    table = []
    for t in THRESHOLDS:
        lo = oof.confidence < t
        caught = (lo & wrong).sum() / wrong.sum()   # yanlış tahminlerin ne kadarı işaretlendi
        lost = (lo & right).sum() / right.sum()     # doğru tahminlerin ne kadarı boşuna işaretlendi
        table.append({"threshold": t, "coverage": (~lo).mean(),
                      "acc_above": oof.correct[~lo].mean(), "acc_below": oof.correct[lo].mean() if lo.any() else np.nan,
                      "errors_caught": caught, "correct_lost": lost, "youden_j": caught - lost})
        r = table[-1]
        log(f"{t:>5.2f} {100 * r['coverage']:>11.1f}% {r['acc_above']:>12.3f} {r['acc_below']:>12.3f} "
            f"{100 * caught:>14.1f}% {100 * lost:>16.1f}% {r['youden_j']:>6.3f}")
    # Eşik = Youden J'yi (yakalanan hata oranı - boşuna işaretlenen doğru oranı) en büyük yapan değer.
    # Eşitlikte küçük eşik seçilir (filtreyi daha az devre dışı bırakır).
    best_j = max(r["youden_j"] for r in table)
    threshold = min(r["threshold"] for r in table if r["youden_j"] >= best_j - 1e-9)
    chosen = next(r for r in table if r["threshold"] == threshold)
    log(f"\nSeçilen düşük güven eşiği: {threshold}  (Youden J = {best_j:.3f})\n"
        f"   -> yanlış tahminlerden yakalanan: %{100 * chosen['errors_caught']:.0f} | "
        f"boşuna işaretlenen doğru tahmin: %{100 * chosen['correct_lost']:.0f}")

    # 2) Son model: 1000 sorunun tamamı
    pipe = _selected_pipeline(params).fit(df["question"].tolist(), df["topic"].to_numpy())
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)

    test_res = RESULTS / "step5_test_results.csv"
    test_f1 = None
    if test_res.exists():
        tr = pd.read_csv(test_res, encoding="utf-8").query("representation == @rep and model == @model")
        test_f1 = round(float(tr["test_macro_f1"].iloc[0]), 4) if len(tr) else None
    cv_f1 = pd.read_csv(RESULTS / "step3_cv_best.csv", encoding="utf-8") \
        .query("representation == @rep and model == @model")["f1_mean"].iloc[0]
    meta = {
        "representation": rep, "model": model, "params": params,
        "labels": list(pipe.classes_), "n_train": len(df),
        "low_confidence_threshold": threshold,
        "cv_macro_f1": round(float(cv_f1), 4), "test_macro_f1": test_f1,
        "sklearn_version": sklearn.__version__,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    MODEL_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\nKaydedildi: {MODEL_PATH.relative_to(ROOT)}  ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    log(f"Bilgi dosyası: {MODEL_META.relative_to(ROOT)}")

    # 3) Kontrol: dosyadan yüklenen model, bellekteki modelle aynı tahminleri veriyor mu?
    global _MODEL, _META
    _MODEL = _META = None
    loaded = joblib.load(MODEL_PATH)
    same = (loaded.predict(df["question"].tolist()) == pipe.predict(df["question"].tolist())).all()
    log(f"Yükleme kontrolü (1000 eğitim sorusunda aynı tahmin): {'geçti' if same else 'BAŞARISIZ'}")

    log("\nÖrnek sorular (ders notlarındaki konulardan, eğitim/test setinde olmayan):")
    for q in EXAMPLE_QUESTIONS:
        r = predict_topic(q)
        alt = ", ".join(f"{a['topic']} {a['confidence']:.2f}" for a in r["alternatives"])
        flag = "  [düşük güven]" if r["low_confidence"] else ""
        log(f"  {q}\n      -> {r['topic']} ({r['confidence']:.2f}){flag}   diğer: {alt}")

    pd.DataFrame(table).to_csv(RESULTS / "step6_confidence_thresholds.csv", index=False, encoding="utf-8")
    (RESULTS / "step6_final_model_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nÇıktılar models/ ve results/ klasörlerine yazıldı.")


EXAMPLE_QUESTIONS = [
    "Backpropagation neden zincir kuralını kullanır?",
    "Lojistik regresyonda sigmoid fonksiyonu ne işe yarar?",
    "SVM'de margin nasıl maksimize edilir?",
    "Konveks bir fonksiyonun yerel minimumu neden global minimumdur?",
    "Uniform cost search hangi durumda BFS'ten farklı davranır?",
    "Word2Vec'te negative sampling nedir?",
]

_MODEL = None
_META = None


def load_model():
    """Kaydedilmiş modeli bir kez yükler ve bellekte tutar."""
    global _MODEL, _META
    if _MODEL is None:
        import joblib

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH} yok. Önce: python ml_model.py train-final")
        _MODEL = joblib.load(MODEL_PATH)
        _META = json.loads(MODEL_META.read_text(encoding="utf-8"))
    return _MODEL, _META


def predict_topic(question: str, top_k: int = 2) -> dict:
    """
    Bir sorunun konusunu tahmin eder. Proje 3'teki topic_detect aracı bunu çağırır.
    Dönen sözlük:
        topic           en olası konu (= docs/ altındaki klasör adı)
        confidence      o konunun olasılığı (0-1)
        low_confidence  confidence eşiğin altındaysa True -> konu filtresi güvenilir değil
        alternatives    sonraki en olası konular ve olasılıkları
    """
    pipe, meta = load_model()
    proba = pipe.predict_proba([question])[0]
    order = np.argsort(proba)[::-1]
    classes = pipe.classes_
    top = order[0]
    return {
        "topic": str(classes[top]),
        "confidence": round(float(proba[top]), 4),
        "low_confidence": bool(proba[top] < meta["low_confidence_threshold"]),
        "alternatives": [{"topic": str(classes[i]), "confidence": round(float(proba[i]), 4)}
                         for i in order[1:1 + top_k]],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="StudyRoute konu sınıflandırıcıları")
    p.add_argument("command", choices=["cv", "test", "train-final", "predict"],
                   help="cv: 15 deney | test: bağımsız test seti | train-final: seçilen modeli kaydet | "
                        "predict: bir soruyu sınıflandır")
    p.add_argument("question", nargs="?", help="predict için soru metni")
    p.add_argument("--force", action="store_true", help="test sonuçları varken yeniden çalıştır")
    args = p.parse_args()
    if args.command == "cv":
        run_cv()
    elif args.command == "test":
        run_test(force=args.force)
    elif args.command == "train-final":
        train_final()
    elif args.command == "predict":
        if not args.question:
            p.error('predict için bir soru yazın: python ml_model.py predict "soru"')
        print(json.dumps(predict_topic(args.question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
