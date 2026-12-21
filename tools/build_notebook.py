import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "CellVision.ipynb"
SRC = ROOT / "src/cellvision"


def definitions(path):
    lines = path.read_text(encoding="utf8").splitlines()
    blocks = {}
    for item in ast.parse("\n".join(lines)).body:
        if isinstance(item, (ast.ClassDef, ast.FunctionDef)):
            start = (item.decorator_list or [item])[0].lineno
            blocks[item.name] = "\n".join(lines[start - 1:item.end_lineno])
    return blocks


def build():
    cells = []

    def add(kind, text):
        cell = dict(id=f"cv-{len(cells):03}", cell_type=kind, metadata={},
                    source=dedent(text).strip().splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    def step(note, *code):
        add("markdown", dedent(note).strip().replace("\n    ", "\n"))
        if code:
            add("code", "\n\n".join(dedent(s).strip() for s in code))

    ds, pre, seg, vis, compare = [definitions(SRC / (name + ".py")) for name in
        ("dataset", "preprocessing", "segmentation", "preview", "segmentation_preview")]
    step("""
    # CellVision · Mikroskop görüntülerinde çekirdek sayımı
    **Dijital Görüntü Çözümleme | 01 Veri ve ön işleme · 02 Segmentasyon ve sayım · 03 Deneyler · 04 Canlı demo**

    Birbirine dokunan iki çekirdek tek beyaz bölge oluşturursa kaç nesne sayarız?
    Aynı maskeyi önce bağlantıya, sonra içerideki mesafe tepelerine göre ayıracağız.

    **Çalıştırma** · Python 3.13 ve Jupyter ile ilk hücreden başlayıp **Shift + Enter** kullan.
    Gerekirse önce ayrı bir hücrede `%pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 pillow==13.0.0`
    çalıştırıp çekirdeği yeniden başlat. Projenin Python modüllerine ihtiyaç yok.
    İlk veri kurulumu için internet, curl ve yazılabilir bir klasör gerekir.
    İndirilen arşivler saklandığında çevrimdışı çalışabilirsin.
    """)
    step("## 01 · Veriden ön plan maskesine\nOpenCV görüntüyü işler, NumPy pikselleri dizi olarak tutar. PNG gösterimi renk sırasını korur.", """
    from pathlib import Path
    from zipfile import ZipFile
    from dataclasses import dataclass, astuple
    from heapq import heapify, heappop, heappush
    from itertools import count
    import hashlib
    import subprocess
    import unittest
    import cv2
    import numpy as np
    from IPython.display import Image, display

    def tiff_oku(path):
        logger = cv2 if hasattr(cv2, "getLogLevel") else cv2.utils.logging
        previous = logger.getLogLevel()
        try:
            logger.setLogLevel(2)
            return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        finally:
            logger.setLogLevel(previous)

    def goster(frame, width=600):
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("Görüntü PNG biçimine dönüştürülemedi")
        display(Image(data=encoded.tobytes(), width=width))

    print("OpenCV", cv2.__version__, "· NumPy", np.__version__)
    """)
    constants = (SRC / "dataset.py").read_text().split("BASE = ", 1)[1].split("def archive")[0]
    step("""### 1. Veri kaynağı ve arşiv denetimi
    [BBBC039 v1](https://bbbc.broadinstitute.org/BBBC039) (Caicedo ve ark., 2018, CC0) floresan görüntüler içerir.
    Yerel arşivler varsa yeniden indirmiyoruz. SHA-256 denetimi eksik veya değişmiş dosyaları yakalar.""",
         'DATA = Path("data")\nBASE = ' + constants, ds["archive"])
    step("""### 2. Ayar ve test ayrımı
    Resmî doğrulama listesi ayar içindir. Test listesini daha sonra değerlendirmek üzere ayırıyoruz.
    Notebook tek başına açıldığında eksik listeleri resmî arşivden oluşturur.""",
         ds["sample_ids"], """
    with archive("metadata.zip") as metadata:
        for group in ("validation", "test"):
            path = DATA / (group + ".txt")
            if not path.exists():
                rows = metadata.read("metadata/" + path.name).decode().splitlines()
                path.write_text("".join(Path(s).stem + "\\n" for s in rows), encoding="utf8")
    print("Ayar", len(sample_ids("tune")), "· Test", len(sample_ids("test")))
    """)
    step("""### 3. Referans etiketlerini çözme
    OpenCV renkleri BGR sırasında okur. Kırmızı kanalın indeksi 2'dir.
    Aynı renkteki kopuk alanlara ayrı kimlik veririz. Bu işlem yalnızca referansı hazırlar.""", ds["decode_labels"])
    step("16 bit TIFF ve etiket haritası aynı boyutta olmalı. Referans yalnızca kontrol ve değerlendirme içindir.", ds["read_pair"].replace(
         'cv2.imread(str(DATA / "raw" / f"{name}.tif"), cv2.IMREAD_UNCHANGED)',
         'tiff_oku(DATA / "raw" / f"{name}.tif")'))
    step("""### 4. Görüntü ve maske çiftlerini hazırlama
    Bu hücre 50 ayar ve 50 test çiftini kurar. Aynı adlı veri dosyalarını arşivden yeniden oluşturur.
    Test grubunda sayım yapılmaz.""", ds["main"].replace("def main(", "def veriyi_hazirla("), "veriyi_hazirla()")
    step("### 5. Görüntü seçimi\nİlk üç örnek için sıra numarasını 0, 1 veya 2 yapabilirsin. Sonraki hücreleri tekrar çalıştır.", """
    sira = 0
    name = sample_ids("tune")[sira]
    image, reference = read_pair(name)
    print(name.split("_w")[0], image.shape, image.dtype, image.min(), image.max())
    """)
    step("""### 6. Gri tonlama ve kontrast aralığı
    TIFF zaten tek kanallı. Yoğunlukların %1 ve %99,8 yüzdelikleri arasını 0–255 aralığına yayıyoruz.
    Bu sayede birkaç aşırı parlak piksel diğer çekirdekleri karartmaz.""", pre["grayscale"], """
    gray = grayscale(image)
    goster(gray)
    """)
    body = dedent(pre["preprocess"].partition("\n")[2]).strip()
    def part(start, stop):
        return body[body.index(start):body.index(stop)].strip()
    step("### 7. Gauss filtresi\n5×5 komşuluğu yumuşatırız. Büyük filtreler birbirine yakın çekirdekleri birleştirebilir.",
         part("filtered =", "clahe ="), "goster(filtered)")
    step("### 8. Yerel kontrast (CLAHE)\nGörüntüyü 8×8 bölgeye ayırıp yerel farkları belirginleştiririz. Kırpma sınırı gürültünün büyümesini kısıtlar.",
         part("clahe =", "if gray.min"), "goster(clahe)")
    step("### 9. Otsu eşikleme\nOtsu iki sınıfın kendi içlerindeki ağırlıklı varyansını en aza indiren eşiği seçer. Sabit görüntüde ön plan yoktur.",
         part("if gray.min", "kernel ="), "print('Piksel değerleri', np.unique(otsu))\ngoster(otsu)")
    step("### 10. Morfolojik açma ve kapama\nAçma küçük beyaz parçaları, kapama küçük siyah boşlukları azaltır. Solda açma, sağda kapama sonucu var.",
         part("kernel =", "return Stages"), "goster(np.hstack([opened, mask]), 850)")
    step("### 11. Tekrar kullanılabilir ön işleme\nYukarıdaki adımları tek fonksiyonda topluyoruz. İki yoldan elde edilen maskeler birebir eşleşmeli.",
         pre["Stages"], pre["preprocess"], "stages = preprocess(image)\nnp.testing.assert_array_equal(mask, stages.mask)\nprint('Ön plan pikseli', np.count_nonzero(mask))")
    step("### 12. Üç örnekte ara sonuçlar\nMerkezden alınan kesitlerde yeşil alan tahmini, pembe sınır referansı gösterir.",
         vis["panel"].replace("def panel(", "def on_panel("),
         vis["main"].replace("def main(", "def on_izleme(").replace("panel(", "on_panel(").split("    path =")[0] + "    return np.vstack(rows)",
         "goster(on_izleme(), 1050)")
    step("""## 02 · Aynı maskede iki sayım yöntemi
    ### 13. Bağlı bileşenler
    Yatay, dikey veya çapraz komşular bağlıdır. 0 arka planı, her pozitif sayı bir nesneyi temsil eder.
    Etiketleri sayarak her nesnenin alanını piksel cinsinden buluruz.""", seg["Segmentation"], seg["_components"], seg["_result"], seg["connected_components"],
         'cc = connected_components(mask)\nprint("Bağlı bileşen sayısı", cc.count, "· İlk beş alan", cc.areas[:5])')
    ws = seg["watershed"]
    step("""### 14. Mesafe dönüşümü
    Beyaz bir piksel en yakın arka plan pikselinden ne kadar uzakta? Açık renkli tepeler çekirdek merkezi adaylarıdır.
    Kenarlara birer piksel sıfır ekleyerek görüntüye değen nesneleri de işliyoruz.""",
         "n, parts = _components(mask)", dedent(ws[ws.index("    parts = np.pad"):ws.index("    size =")]),
         "goster(cv2.normalize(distance[1:-1, 1:-1], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U))")
    step("""### 15. Başlangıç işaretleri
    Yarıçapı 10 piksel olan komşulukta en yüksek değerleri arıyoruz. Düz bir tepe tek işaret sayılır.
    Küçük yarıçap fazla bölmeye, büyük yarıçap yakın merkezlerin kaybolmasına yol açabilir.""",
         "peak_radius = 10", dedent(ws[ws.index("    size ="):ws.index("    owner =")]), """
    markers = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    dots = cv2.dilate(peaks[1:-1, 1:-1].astype(np.uint8), np.ones((5, 5), np.uint8))
    markers[dots > 0] = (0, 90, 255)
    print("İlk işaret sayısı", total - 1)
    goster(markers)
    """)
    step("""### 16. Watershed ile etiket yayılımı
    Mesafeyi negatif alınca merkezler çukura dönüşür. Öncelik kuyruğu en düşük seviyeyi önce işler.
    Etiketler maskenin dışına çıkamaz. Eşit seviyede kuyruğa ilk giren önce yayılır.""", seg["_flood"])
    step("""### 17. İşaretleri nesnelere dönüştürme
    Birden çok işaret içeren bölgeyi böleriz. Tek işaretli ve işaretsiz ayrı bölgeleri birer nesne olarak koruruz.
    Sonunda eklediğimiz çerçeveyi kaldırırız.""", ws, """
    split = watershed(mask, peak_radius=peak_radius)
    print("Watershed sayısı", split.count, "· İlk beş alan", split.areas[:5])
    for result in (cc, split):
        np.testing.assert_array_equal(result.labels > 0, mask > 0)
        assert result.areas.sum() == np.count_nonzero(mask)
    """)
    step("### 18. Seçilen görüntüde sınırlar\nSoldan sağa bağlı bileşenler, Watershed ve referans. Sarı çizgiler nesne sınırlarını gösterir.",
         compare["overlay"], """
    frames = [overlay(gray, label) for label in (cc.labels, split.labels, reference)]
    goster(np.hstack(frames), 1080)
    print("Bağlı bileşenler", cc.count, "· Watershed", split.count, "· Referans", int(reference.max()))
    """)
    step("""### 19. Üç örneği karşılaştırma
    Sayılar tam görüntüye, kesitler merkezdeki 240×240 piksele aittir. A02_s1 ve B12_s2'de temas eden çiftlere,
    B04_s4'te sol üstteki delikli çekirdeğin fazla bölünmesine dikkat et.""", compare["panel"].replace("print(name,", "print(name.split('_w')[0],"),
         'goster(np.vstack([panel(key) for key in sample_ids("tune")[:3]]), 960)')
    step("""### 20. Kontrollü deney
    İki daireyi bilerek birleştiriyoruz. Aynı beyaz alanı paylaşan iki yöntem farklı sayılar verebilir.
    Bu nedenle ön plan IoU ve Dice tek başına ayırma başarısını göstermez.""", """
    demo = np.zeros((60, 80), np.uint8)
    for x in (25, 51):
        cv2.circle(demo, (x, 30), 16, 255, -1)
    a, b = connected_components(demo), watershed(demo)
    print("Beklenen 2 · Bağlı bileşenler", a.count, "· Watershed", b.count)
    goster(np.hstack([overlay(demo, a.labels), overlay(demo, b.labels)]), 480)
    """)
    metrics = definitions(SRC / "metrics.py")
    exp = definitions(SRC / "experiment.py")
    step("""## 03 · Başarı ölçümü ve deneyler
    ### 21. Örtüşme ve sayım
    Pozitif etiketleri tek ön plan kabul ediyoruz. IoU kesişim / birleşim,
    Dice ise kesişimin iki katı / iki alanın toplamıdır. İki ön plan da boşsa iki skor da 1.
    Sayım hatası farklı pozitif kimlik sayıları arasındaki mutlak farktır.""",
         metrics["evaluate"], 'print(evaluate(np.array([[1, 1]]), np.array([[2, 3]])))')
    step("""### 22. Eşleştirilmiş süre ölçümü
    Her maskede birer ısınma ve dört ölçüm yapıyoruz. Başlama sırası değişiyor.
    Medyan süre yalnızca etiketleme, sayım ve alan hesabını kapsıyor. Ön işleme, dosya okuma ve puanlama hariç.
    02 varsayılanları sabit kalıyor. Referans yalnızca puanlamada kullanılıyor.""",
         "from statistics import mean, median\nfrom time import perf_counter_ns\nimport csv",
         exp["benchmark"], exp["run_experiment"], exp["summarize"], exp["save_csv"])
    step("""### 23. Ayrılmış 50 görüntü
    Her görüntü eşit ağırlıklı. İki yöntem aynı beyaz pikselleri farklı etiketlere böldüğü için
    her satırda IoU ve Dice eşit olmalı. CSV için isteğe bağlı olarak
    `save_csv(Path("deney.csv"), rows)` çalıştırabilirsin.""", """
    rows = run_experiment()
    assert all(r["cc_iou"] == r["ws_iou"] and r["cc_dice"] == r["ws_dice"] for r in rows)
    print("Yöntem    N    Referans   Tahmin     MAE      IoU     Dice       ms")
    for r in summarize(rows):
        print(f"{r['method']:6} {r['images']:4} {r['reference']:10.2f} {r['predicted']:8.2f} "
              f"{r['error']:7.2f} {r['iou']:8.4f} {r['dice']:8.4f} {r['ms']:8.2f}")
    print("Watershed hatası daha düşük olan görüntü sayısı", sum(r["ws_error"] < r["cc_error"] for r in rows))
    """)
    step("""### 24. Görüntü başına mutlak hata
    Her sütun aynı görüntünün iki sonucunu bağlıyor. Soldan sağa CC hatası artıyor.
    Turuncu nokta mavinin altındaysa Watershed sayımı referansa daha yakın.""",
         exp["error_chart"], "goster(error_chart(rows), 1000)")
    step("""### 25. En büyük Watershed hatası
    Her referans etiketini en fazla ortak piksele sahip pozitif Watershed etiketine bağlıyoruz.
    Kesişmeyenleri ayrı sayıyoruz. Soldan sağa CC, Watershed ve referans kesitlerinde
    ortadaki kümeyi karşılaştır. A12_s7 örneğinde dokuz referansın baskın tahmini aynı.
    Bu yerel inceleme bire bir nesne eşleştirmesi sağlamaz.""",
         exp["analyze_error"], "goster(analyze_error(rows), 900)")
    ui = definitions(SRC / "demo.py")
    step("""## 04 · Tek görüntüyle canlı demo
    ### 26. Dosyayı açma ve ortak analiz
    PNG, JPEG veya TIFF başlığını önce Pillow ile denetliyoruz. OpenCV piksel derinliğini korur.
    İki yöntem aynı son maskeyi alır. Orijinalin 16 bit gri önizlemesinde parlaklık aralığı
    ekrana uyarlanır. Bu aşamada referans kullanılmaz.""",
         "from io import BytesIO\nfrom PIL import Image as PILImage",
         ui["decode_upload"], ui["compare_image"])
    step("""### 27. Görüntü seçimi
    **Örnek** için 1 (A02_s1), 2 (B04_s4) veya 3 (B12_s2) seç.
    **Kendi görüntün** için dosyayı Notebook'un yanına koy ve örneğin
    `dosya = "hucre.tif"` yaz. Koyu zeminde parlak çekirdekler beklenir.
    Seçimi değiştirdiğinde 27–30 arasını tekrar çalıştır. Önceki deneyler değişmez.""", """
    ornek = 1
    dosya = ""
    demo_ref = None
    demo_image = None
    if dosya:
        with Path(dosya).open("rb") as stream:
            demo_image = decode_upload(stream.read(10 * 1024 * 1024 + 1))
        print(Path(dosya).name, "· Referans yok")
    else:
        if ornek not in (1, 2, 3):
            raise ValueError("1, 2 veya 3 seçin.")
        demo_key = sample_ids("tune")[ornek - 1]
        demo_image, demo_ref = read_pair(demo_key)
        print(demo_key.split("_w")[0])
    print("Boyut", demo_image.shape, "· Veri türü", demo_image.dtype)
    """)
    step("""### 28. Ön planı izle
    Üst sırada soldan sağa orijinal, gri tonlar ve Gauss filtresi var.
    Alt sırada CLAHE, Otsu ve açma-kapama sonrası son maskeyi karşılaştır.
    Beyaz bölgeler sayım için kullanılır.""", """
    original, stages_demo, demo_cc, demo_ws = compare_image(demo_image)
    frames_demo = [cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) for frame in
                   (stages_demo.gray, stages_demo.filtered, stages_demo.clahe,
                    stages_demo.otsu, stages_demo.mask)]
    goster(np.vstack([np.hstack([original, *frames_demo[:2]]), np.hstack(frames_demo[2:])]), 1080)
    """)
    step("""### 29. Etiketleri karşılaştır
    Solda bağlı bileşenler, sağda Watershed. Sarı sınırların temas noktalarında
    nereden geçtiğine bak. Sayılar görüntünün tamamını kapsar.""", """
    print("Bağlı bileşenler", demo_cc.count, "· Watershed", demo_ws.count)
    goster(np.hstack([overlay(stages_demo.gray, result.labels) for result in (demo_cc, demo_ws)]), 1080)
    """)
    step("""### 30. Yalnızca referanslı örneği değerlendir
    Referans varsa sayım farkını iki yöntem için ayrı hesaplıyoruz. Ön plan aynı olduğu
    için IoU ve Dice ortak. Kendi dosyanda referans olmadığı için skor hesaplanmaz.""", """
    if demo_ref is not None:
        score_cc, score_ws = [evaluate(demo_ref, result.labels) for result in (demo_cc, demo_ws)]
        print("Referans", score_cc["reference"], "· Mutlak hata · Bağlı bileşenler",
              score_cc["error"], "· Watershed", score_ws["error"])
        print(f"Ortak ön plan · IoU {score_cc['iou']:.4f} · Dice {score_cc['dice']:.4f}")
    else:
        print("Bu dosyanın referansı yok. Her iki sayı da tahmindir.")
    """)
    for name, title in (("dataset", "Veri grupları ve etiketler"), ("preprocessing", "Gürültü, sabit görüntü ve renk sırası"), ("segmentation", "Temas, ayrı nesneler, boş maske ve alanlar"),
                        ("metrics", "Örtüşme ve mutlak sayım hatası"), ("demo", "Dosya okuma ve iki yöntemle sayım")):
        step("### Kontrol · " + title, *definitions(ROOT / f"tests/test_{name}.py").values())
    step("### Testleri çalıştır\nTest sınıflarını açıkça seçiyoruz. Bunlar yazılım kontrolleridir, ayrılmış 50 görüntüdeki başarı ölçümü değildir.", """
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (DatasetTests, PreprocessingTests, SegmentationTests, MetricsTests, DemoTests))
    report = unittest.TextTestRunner(verbosity=1).run(suite)
    assert report.wasSuccessful()
    """)
    step("""## Sonuç
    Bağlı bileşenler temas eden çekirdekleri tek nesne sayabilir. Watershed bunları ayırabilir,
    ancak tek çekirdeği de bölebilir. Sayının artması tek başına iyileşme kanıtı değildir.
    50 test görüntüsünde ortalama mutlak hata 24,36’dan 8,86’ya düştü. Watershed daha uzun sürdü.
    Fazla ve eksik sayımlar birbirini dengeleyebilir. Bu ölçüm tek tek nesnelerin doğru ayrıldığını kanıtlamaz.""")
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf8")
