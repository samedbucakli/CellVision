# CellVision

Dijital Görüntü Çözümleme final projesi. Mikroskop görüntülerinde çekirdekleri ayırıp saymak için bağlı bileşen analizi ile Watershed yöntemini karşılaştırmayı amaçlar.

**Araştırma sorusu** — Temas eden çekirdeklerde Watershed, aynı ön plan maskesi üzerinden yapılan bağlı bileşen sayımının hatasını azaltıyor mu?

## 01 · Veri ve ön işleme

Depo kökünde Python 3.13 ile çalıştırın. İlk veri kurulumu internet gerektirir.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m cellvision.dataset
python -m unittest discover -s tests -v
python -m cellvision.preview
```

[BBBC039 v1](https://bbbc.broadinstitute.org/BBBC039) (CC0) üzerindeki parlak çekirdekler için
`cellvision.preprocessing.preprocess(image).mask` özgün boyutta bir uint8 dizi döndürür.
Arka plan 0, ön plan 255'tir. TIFF dosyalarını `cv2.IMREAD_UNCHANGED` ile okuyun.
Girdi 8 veya 16 bit gri, BGR ya da BGRA olabilir. Koyu çekirdekler otomatik ters çevrilmez.

16 bit gri görüntüde %1 ve %99,8 yüzdelikleri 0–255 aralığına yayılır. Aralık
çökerse minimum ve maksimum kullanılır. Gauss filtresi (5×5) gürültüyü azaltır,
CLAHE (8×8 bölge, sınır 2) yerel kontrastı artırır. Otsu tek bir eşik seçer.
3×3 elipsle açma ve kapama küçük lekeleri ve boşlukları azaltır.
Zayıf sinyal kaybolabilir, temas eden çekirdekler birleşik kalabilir.
Nesne ayrımı, sayım ve yöntem karşılaştırması sonraki aşamalardadır.

### Ayar grubundan görsel kontrol

Her satır aynı görüntünün merkezinden 240×240 piksel gösterir. Son sütunda
yeşil alan üretilen maskeyi, pembe çizgi referans sınırlarını gösterir.
Kırpma yalnızca gösterim içindir.

![Üç ayar görüntüsünün ön işleme adımları](results/on_isleme.png)

- [Veri kaynağı, lisans ve bölümler](data/README.md)
