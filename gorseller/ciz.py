"""
ciz.py - README görsellerini results/ klasöründeki sonuç dosyalarından çizer
============================================================================
    pip install fonttools uharfbuzz pandas
    python gorseller/ciz.py

Hiçbir sayı elle yazılmaz: sonuçlar değişirse script yeniden çalıştırılır, görseller güncellenir.
Yazılar path'e çevrilir; böylece SVG'ler her bilgisayarda aynı görünür. Hareket eden "trenler"
yalnızca CSS ile yapılır ve işletim sisteminde hareket azaltma açıksa durur.

Çıktılar: harita, deneyler, aktarma, bilet (her biri -acik.svg ve -koyu.svg) + karisiklik.stl
Yazı tipi: Overpass (SIL Open Font License), ilk çalıştırmada indirilir.
"""
from __future__ import annotations

import urllib.request
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

BURASI = Path(__file__).resolve().parent
SONUC = BURASI.parent / "results"
FONT = BURASI / ".font" / "Overpass.ttf"
FONT_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/overpass/Overpass%5Bwght%5D.ttf"

KONULAR = ["deep_learning", "machine_learning", "nlp", "optimization", "search_algorithms"]
AD = {"deep_learning": "Derin öğrenme", "machine_learning": "Makine öğrenmesi", "nlp": "NLP",
      "optimization": "Optimizasyon", "search_algorithms": "Arama"}
# Açık zeminde koyu, koyu zeminde parlak tonlar: hatlar ve yazılar iki temada da net okunur.
TEMA = {"acik": {"zemin": "#ffffff", "murekkep": "#0b141d", "soluk": "#33404c", "cizgi": "#a9b4bf", "plaka": "#ffffff",
                 "hat": dict(zip(KONULAR, ("#cc1257", "#0b5fd0", "#b86e00", "#087a4b", "#6a30e0")))},
        "koyu": {"zemin": "#0d1117", "murekkep": "#ffffff", "soluk": "#d3dce4", "cizgi": "#5c6975", "plaka": "#0d1117",
                 "hat": dict(zip(KONULAR, ("#ff5c97", "#58a6ff", "#ffc53d", "#3ddc97", "#b197ff")))}}


# ---------------------------------------------------------------- yazı -> path
class Yazi:
    def __init__(self):
        if not FONT.exists():
            FONT.parent.mkdir(exist_ok=True)
            FONT.write_bytes(urllib.request.urlopen(FONT_URL, timeout=60).read())
        self.kesim = {}

    def _al(self, w):
        if w not in self.kesim:
            f = instantiateVariableFont(TTFont(FONT), {"wght": w})
            b = BytesIO()
            f.save(b)
            self.kesim[w] = (f, f.getGlyphSet(), hb.Font(hb.Face(b.getvalue())), f["head"].unitsPerEm)
        return self.kesim[w]

    def __call__(self, metin, x, y, boy, w=500, hiza="sol"):
        f, gs, hf, upm = self._al(w)
        buf = hb.Buffer()
        buf.add_str(metin)
        buf.guess_segment_properties()
        hb.shape(hf, buf)
        k = boy / upm
        en = sum(p.x_advance for p in buf.glyph_positions) * k
        x -= {"sol": 0, "orta": en / 2, "sag": en}[hiza]
        pen = SVGPathPen(gs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for g, p in zip(buf.glyph_infos, buf.glyph_positions):
            gs[f.getGlyphName(g.codepoint)].draw(
                TransformPen(pen, (k, 0, 0, -k, x + p.x_offset * k, y - p.y_offset * k)))
            x += p.x_advance * k
        return pen.getCommands(), en


YAZI = Yazi()


class Tuval:
    def __init__(self, en, boy, tema, baslik):
        self.en, self.boy, self.t, self.baslik, self.p, self.css = en, boy, TEMA[tema], baslik, [], ""

    def ekle(self, s):
        self.p.append(s)

    def yazi(self, m, x, y, boy=18, w=500, renk=None, hiza="sol"):
        d, en = YAZI(m, x, y, boy, w, hiza)
        self.ekle(f'<path d="{d}" fill="{renk or self.t["murekkep"]}"/>')
        return en

    def cizgi(self, x1, y1, x2, y2, renk=None, k=1.5, ek=""):
        self.ekle(f'<path d="M{x1:g} {y1:g}L{x2:g} {y2:g}" stroke="{renk or self.t["cizgi"]}" stroke-width="{k}" {ek}/>')

    def yaz(self, yol):
        yol.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.en} {self.boy}" width="{self.en}" '
            f'height="{self.boy}" fill="none" role="img"><title>{escape(self.baslik)}</title>'
            f'<style>{self.css}</style>' + "\n".join(self.p) + "</svg>\n", encoding="utf-8")


def yol(noktalar, r=16):
    """Köşeleri yuvarlatılmış çok parçalı çizgi (metro haritası dönüşü)."""
    d = f"M{noktalar[0][0]:g} {noktalar[0][1]:g}"
    for a, b, c in zip(noktalar, noktalar[1:], noktalar[2:]):
        def yakin(u):
            m = ((u[0] - b[0]) ** 2 + (u[1] - b[1]) ** 2) ** .5
            q = min(r, m / 2) / m if m else 0
            return b[0] + (u[0] - b[0]) * q, b[1] + (u[1] - b[1]) * q
        (x1, y1), (x2, y2) = yakin(a), yakin(c)
        d += f"L{x1:.1f} {y1:.1f}Q{b[0]:g} {b[1]:g} {x2:.1f} {y2:.1f}"
    return d + f"L{noktalar[-1][0]:g} {noktalar[-1][1]:g}"


# ---------------------------------------------------------------- 1) hat haritası
DURAK = {
    "deep_learning": [(510, "MIT giriş"), (650, "CS229 notları"), (812, "Backpropagation")],
    "machine_learning": [(536, "Regresyon"), (627, "Üretici"), (703, "SVM"), (784, "k-Means"), (860, "PCA")],
    "nlp": [(670, "Kelime vektörleri")],
    "optimization": [(575, "Konveks optimizasyon"), (800, "Öğrenme teorisi")],
    "search_algorithms": [(670, "Problem çözme ve arama")],
}


def harita(tema):
    c = Tuval(1200, 690, tema, "StudyRoute hat haritası: soru topic_detect aktarmasında beş konu hattından "
              "birine yönlenir, o hattın ders notlarında aranır ve LLM kaynaklı cevabı yazar. "
              "Yüklenen PDF ise file_read ekspres hattından gider.")
    t = c.t
    HAT = t["hat"]
    c.yazi("StudyRoute", 38, 78, 72, 800)
    c.yazi("Her soru önce doğru hatta biner, sonra cevabını o hattın ders notlarında arar.", 41, 120, 26, 500, t["soluk"])
    Y, ARA, DAR, KAL = 380, 78, 14, 13
    son, trenler = 1008, []
    c.ekle(f'<path d="M52 {Y}H150M{son} {Y}H1128" stroke="{t["murekkep"]}" stroke-width="{KAL}"/>')
    for i, k in enumerate(KONULAR):
        n = i - 2
        y0, y1 = Y + n * DAR, Y + n * ARA
        dy = abs(y1 - y0)
        g = 170 + (2 - abs(n)) * 14
        orta = [(150, y0), (g, y0), (g + dy, y1), (1158 - g - dy, y1), (1158 - g, y0), (son, y0)]
        c.ekle(f'<path d="{yol(orta)}" stroke="{HAT[k]}" stroke-width="{KAL}"/>')
        trenler.append(yol([(52, Y), (149, Y), *[p for p in orta[1:-1]], (son, y0), (son + 14, Y), (1128, Y)]))
    # ekspres hat
    ey, kap = 618, 46
    eks = [(300, ey), (son - (ey - Y - kap), ey), (son, Y + kap)]
    c.ekle(f'<path d="{yol(eks)}" stroke="{t["murekkep"]}" stroke-width="{KAL}"/>')
    c.ekle(f'<path d="{yol(eks)}" stroke="{t["zemin"]}" stroke-width="5"/>')
    trenler.append(yol(eks + [(son, Y), (1128, Y)]))
    # trenler: hat boyunca ilerleyen kısa kesik çizgi
    N, SURE = len(trenler), 21
    pay = 100 / N
    c.css = (f"@keyframes git{{0%{{stroke-dashoffset:30}}{pay:.2f}%,100%{{stroke-dashoffset:-1000}}}}"
             f".tren{{stroke-dasharray:24 3000;stroke-dashoffset:30;animation:git {SURE}s linear infinite}}"
             "@media (prefers-reduced-motion:reduce){.tren{animation:none}}")
    for i, d in enumerate(trenler):
        renk = t["zemin"] if i < 5 else t["murekkep"]
        c.ekle(f'<path class="tren" d="{d}" pathLength="1000" stroke="{renk}" stroke-width="6" '
               f'style="animation-delay:{i * SURE / N:.1f}s"/>')
    # duraklar
    for i, k in enumerate(KONULAR):
        y = Y + (i - 2) * ARA
        en = YAZI(AD[k], 0, 0, 21, 800)[1]
        c.ekle(f'<rect x="286" y="{y - 18}" width="{en + 22:.0f}" height="36" rx="4" fill="{HAT[k]}"/>')
        c.yazi(AD[k], 297, y + 7, 21, 800, t["plaka"])
        for x, ad in DURAK[k]:
            c.ekle(f'<circle cx="{x}" cy="{y}" r="9.5" fill="{t["zemin"]}" stroke="{t["murekkep"]}" stroke-width="4.5"/>')
            c.yazi(ad, x, y - 21, 21, 650, hiza="orta")
    for x in (150, son):
        c.ekle(f'<rect x="{x - 13}" y="{Y - kap}" width="26" height="{2 * kap}" rx="13" fill="{t["zemin"]}" '
               f'stroke="{t["murekkep"]}" stroke-width="5"/>')
    for x in (52, 1128):
        c.ekle(f'<circle cx="{x}" cy="{Y}" r="15" fill="{t["zemin"]}" stroke="{t["murekkep"]}" stroke-width="6"/>')
    c.yazi("Soru", 52, Y + 50, 26, 800, hiza="orta")
    c.yazi("Kaynaklı", 1124, Y + 50, 26, 800, hiza="orta")
    c.yazi("cevap", 1124, Y + 79, 26, 800, hiza="orta")
    c.yazi("topic_detect", 172, Y - 62, 23, 800, hiza="sag")
    c.yazi("LLM", son + 24, Y - 62, 25, 800, hiza="orta")
    c.yazi("doc_search yalnızca seçilen hattın duraklarında arar", 670, 167, 21, 500, t["soluk"], "orta")
    for x, a in ((300, "Senin PDF'in"), (560, "file_read")):
        c.ekle(f'<circle cx="{x}" cy="{ey}" r="{13 if x == 300 else 9.5}" fill="{t["zemin"]}" stroke="{t["murekkep"]}" stroke-width="4.5"/>')
        c.yazi(a, x, ey - 25, 22, 800, hiza="orta")
    c.yazi("Ekspres: sınıflandırma ve indeks yok, cevap doğrudan yüklenen dosyadan", 286, ey + 46, 21, 500, t["soluk"])
    return c


# ---------------------------------------------------------------- 2) 15 deney
TEMSIL = {"tfidf": "TF-IDF", "sbert": "Sentence-BERT", "w2v": "Word2Vec"}
MODEL = {"logreg": "Lojistik regresyon", "svm": "SVM", "random_forest": "Random forest", "knn": "k-NN", "mlp": "MLP"}


def tr(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def deneyler(tema):
    test = pd.read_csv(SONUC / "step5_test_results.csv")
    cv = pd.read_csv(SONUC / "step3_cv_best.csv")
    lider = cv.loc[cv.f1_mean.idxmax()]
    sinir = lider.f1_mean - lider.f1_std / 5 ** .5          # bir standart hata kuralı (5 fold)
    c = Tuval(1200, 790, tema, "15 deneyin çapraz doğrulama ve test Macro-F1 puanları")
    t = c.t
    X = lambda v: 400 + (v - .435) / (.68 - .435) * 800
    ust, alt = 104, 740
    for v in (.45, .50, .55, .60):
        c.cizgi(X(v), ust, X(v), alt, k=2)
        c.yazi(tr(v), X(v), alt + 32, 22, 600, t["soluk"], "orta")
    c.yazi("Macro-F1", 372, alt + 32, 22, 600, t["soluk"], "sag")
    c.ekle(f'<circle cx="410" cy="28" r="8" stroke="{t["murekkep"]}" stroke-width="4"/>'
           f'<circle cx="670" cy="28" r="10" fill="{t["murekkep"]}"/>')
    c.yazi("çapraz doğrulama", 430, 36, 23, 600)
    c.yazi("bağımsız test (250 soru)", 690, 36, 23, 600)
    c.cizgi(X(sinir), ust - 8, X(sinir), alt, t["murekkep"], 3, 'stroke-dasharray="2 8" stroke-linecap="round"')
    c.yazi(f"bir standart hata sınırı {tr(sinir, 3)}", X(sinir), ust - 20, 21, 600, hiza="orta")
    y = ust + 24
    for rep in ("tfidf", "sbert", "w2v"):
        c.yazi(TEMSIL[rep], 0, y + 8, 24, 800)
        for _, r in test[test.representation == rep].sort_values("cv_macro_f1", ascending=False).iterrows():
            secili = (rep, r.model) == ("tfidf", "logreg")
            renk = t["hat"]["deep_learning"] if secili else t["murekkep"]
            c.yazi(MODEL[r.model], 380, y + 8, 22, 800 if secili else 550, renk, "sag")
            a, b = X(r.cv_macro_f1), X(r.test_macro_f1)
            c.cizgi(a, y, b, y, renk, 8 if secili else 4.5, "" if secili else 'opacity=".7"')
            c.ekle(f'<circle cx="{a:.1f}" cy="{y}" r="8" fill="{t["zemin"]}" stroke="{renk}" stroke-width="4"/>'
                   f'<circle cx="{b:.1f}" cy="{y}" r="10" fill="{renk}"/>')
            if secili:
                c.yazi(f"seçilen: {tr(r.test_macro_f1)}", b + 20, y + 8, 23, 800, renk)
            y += 38
        y += 19
    return c


# ---------------------------------------------------------------- 3) aktarma: gerçek konu -> tahmin
def karisiklik():
    d = pd.read_csv(SONUC / "step5_confusion_matrices.csv")
    d = d[(d.representation == "tfidf") & (d.model == "logreg")]
    return {(r["true"], r["pred"]): int(r["count"]) for _, r in d.iterrows()}


def aktarma(tema):
    m = karisiklik()
    c = Tuval(1200, 600, tema, "250 test sorusunun gerçek konusundan tahmin edilen konuya akışı")
    t = c.t
    HAT = t["hat"]
    B, BOS, x1, x2 = 1.75, 24, 240, 950
    c.yazi("Sorunun gerçek konusu", 0, 28, 22, 600, t["soluk"])
    c.yazi("Tahmin edilen hat", x2 + 8, 28, 22, 600, t["soluk"])
    ys, y = {}, 50
    for k in KONULAR:
        ys[k] = y
        y += 50 * B + BOS
    gelen = {k: sum(m.get((g, k), 0) for g in KONULAR) for k in KONULAR}
    yp, y = {}, 50
    for k in KONULAR:
        yp[k] = y
        y += gelen[k] * B + BOS
    sol, sag, yanlis, dogru = dict(ys), dict(yp), [], []
    for g in KONULAR:
        for k in KONULAR:
            n = m.get((g, k), 0)
            if not n:
                continue
            a, b = sol[g] + n * B / 2, sag[k] + n * B / 2
            sol[g] += n * B
            sag[k] += n * B
            o = (x1 + x2) / 2
            s = (f'<path d="M{x1 + 14} {a:.1f}C{o} {a:.1f} {o} {b:.1f} {x2 - 14} {b:.1f}" stroke="{HAT[g]}" '
                 f'stroke-width="{n * B:.2f}" opacity="{{}}"/>')
            (dogru if g == k else yanlis).append(s.format("1" if g == k else ".5"))
    for s in yanlis + dogru:
        c.ekle(s)
    for k in KONULAR:
        h = 50 * B
        c.ekle(f'<rect x="{x1 + 6}" y="{ys[k]:.1f}" width="8" height="{h:.1f}" fill="{HAT[k]}"/>')
        c.yazi(AD[k], x1 - 8, ys[k] + h / 2 - 1, 24, 800, hiza="sag")
        c.yazi("50 soru", x1 - 8, ys[k] + h / 2 + 25, 21, 550, t["soluk"], "sag")
        h = gelen[k] * B
        c.ekle(f'<rect x="{x2 - 14}" y="{yp[k]:.1f}" width="8" height="{h:.1f}" fill="{HAT[k]}"/>')
        c.yazi(AD[k], x2 + 8, yp[k] + h / 2 - 1, 24, 800)
        c.yazi(f"{gelen[k]} soru, {m[(k, k)]} doğru", x2 + 8, yp[k] + h / 2 + 25, 21, 550, t["soluk"])
    return c


# ---------------------------------------------------------------- 4) bilet: 55 soru x 4 arama ayarı
def bilet(tema):
    d = pd.read_csv(SONUC / "step13_retrieval_per_question.csv")
    d["_s"] = d.topic.map(KONULAR.index)
    d = d.sort_values(["_s", "qa_id"])
    ayar = [("true_topic", "Doğru konu elle verildi"), ("no_filter", "Filtre yok, tüm notlar"),
            ("routing_rule", "Tahmin, şüphede ilk iki konu"), ("predicted_topic", "Yalnızca tahmin edilen konu")]
    c = Tuval(1200, 440, tema, "55 sorunun her biri için aranan parça ilk beşte bulundu mu")
    t = c.t
    HAT = t["hat"]
    adim, bosluk = 18.2, 20
    xs = {q: 10 + i * adim + KONULAR.index(k) * bosluk for i, (q, k) in enumerate(zip(d.qa_id, d.topic))}
    for k in KONULAR:
        g = [xs[q] for q in d[d.topic == k].qa_id]
        c.yazi(AD[k], g[0] - 8, 24, 22, 800)
        c.cizgi(g[0] - 8, 40, g[-1] + 8, 40, HAT[k], 7)

    def carpi(x, y):
        c.ekle(f'<path d="M{x - 5:.1f} {y - 5}l10 10m0 -10l-10 10" stroke="{t["murekkep"]}" stroke-width="2.6"/>')

    y = 80
    for anahtar, ad in ayar:
        c.yazi(ad, 2, y, 23, 650)
        bulunan = 0
        for q, k, r in zip(d.qa_id, d.topic, d[f"{anahtar}_rank_strict"]):
            if pd.notna(r) and r <= 5:
                bulunan += 1
                yar = {1: 8.3, 2: 6.9, 3: 5.8}.get(int(r), 4.6)
                c.ekle(f'<circle cx="{xs[q]:.1f}" cy="{y + 24}" r="{yar}" fill="{HAT[k]}"/>')
            else:
                carpi(xs[q], y + 24)
        c.yazi(f"{bulunan}/55", 1198, y + 35, 34, 800, hiza="sag")
        y += 82
    y += 12
    c.ekle(f'<circle cx="10" cy="{y}" r="8.3" fill="{t["murekkep"]}"/><circle cx="190" cy="{y}" r="4.6" fill="{t["murekkep"]}"/>')
    carpi(432, y)
    for x, a in ((28, "ilk sırada"), (204, "4. veya 5. sırada"), (448, "ilk beşte yok")):
        c.yazi(a, x, y + 8, 21, 600, t["soluk"])
    return c


# ---------------------------------------------------------------- 5) karışıklık matrisi, 3B (GitHub .stl görüntüleyicisi)
def stl():
    m, ucgen = karisiklik(), []

    def kutu(x, y, z, a, b, h):
        k = [(x + i * a, y + j * b, z + l * h) for l in (0, 1) for j in (0, 1) for i in (0, 1)]
        for n, (p, q, r, s) in (((0, 0, -1), (0, 2, 3, 1)), ((0, 0, 1), (4, 5, 7, 6)), ((0, -1, 0), (0, 1, 5, 4)),
                                ((0, 1, 0), (2, 6, 7, 3)), ((-1, 0, 0), (0, 4, 6, 2)), ((1, 0, 0), (1, 3, 7, 5))):
            ucgen.extend([(n, k[p], k[q], k[r]), (n, k[p], k[r], k[s])])

    kutu(-2, -2, -2, 54, 54, 2)
    for i, g in enumerate(KONULAR):
        for j, k in enumerate(KONULAR):
            if m.get((g, k)):
                kutu(j * 10 + 1, (4 - i) * 10 + 1, 0, 8, 8, m[(g, k)])
    f = lambda v: " ".join(f"{e:g}" for e in v)
    (BURASI / "karisiklik.stl").write_text("solid karisiklik\n" + "".join(
        f"facet normal {f(n)}\nouter loop\n" + "".join(f"vertex {f(v)}\n" for v in u) + "endloop\nendfacet\n"
        for n, *u in ucgen) + "endsolid karisiklik\n")


if __name__ == "__main__":
    for tema in TEMA:
        for ciz in (harita, deneyler, aktarma, bilet):
            ciz(tema).yaz(BURASI / f"{ciz.__name__}-{tema}.svg")
    stl()
    for p in sorted([*BURASI.glob("*.svg"), *BURASI.glob("*.stl")]):
        print(f"{p.name:<22} {p.stat().st_size / 1024:6.1f} KB")
