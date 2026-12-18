# BBBC039 v1 · U2OS çekirdekleri

[Caicedo ve ark. (2018), BBBC039 v1](https://bbbc.broadinstitute.org/BBBC039),
[Broad Bioimage Benchmark Collection, Ljosa ve ark. (2012)](https://doi.org/10.1038/nmeth.2083).
Broad bu sürümün hak kaydını **CC0** olarak yayımlıyor. 200 gerçek Hoechst
floresan görüntüsü ve elle işaretlenmiş çekirdekler içerir. Her görüntü
520 satır × 696 sütun, tek kanallı 16 bit TIFF'tir. Tek hücre hattı ve
görüntüleme türüyle sınırlıdır.

## Edinme

[Kök kurulumunu](../README.md) izleyin. Python 3.13 ve PATH üzerinde curl gerekir.
`PYTHONPATH=src python -m cellvision.dataset` resmî
[görüntü](https://data.broadinstitute.org/bbbc/BBBC039/images.zip),
[maske](https://data.broadinstitute.org/bbbc/BBBC039/masks.zip) ve
[metadata](https://data.broadinstitute.org/bbbc/BBBC039/metadata.zip)
arşivlerini (toplam yaklaşık 81 MB) `raw/archives/` içinde saklar.
SHA-256 değerleri ilk indirilen kopyalardan hesaplanıp
[dataset.py](../src/cellvision/dataset.py) içinde sabitlenmiştir.
Bozuk arşivde işlem durur. İlgili ZIP'i klasörden çıkarıp komutu tekrarlayın.
Geçerli arşivlerle kurulum çevrimdışı tekrarlanabilir. Kurulum seçilen
TIFF ve türetilmiş PNG dosyalarını yeniden yazar.

## Sabit gruplar ve eşleştirme

| Amaç | Resmî kaynak | Yerel kimlik listesi | Adet |
|---|---|---|---:|
| Ayar, kontrol ve örnek çıktı | metadata/validation.txt | [validation.txt](validation.txt) | 50 |
| Son değerlendirme | metadata/test.txt | [test.txt](test.txt) | 50 |

Listeler resmî sırada, .png uzantısı olmadan tutulur. Kurulum, listeleri
arşivle karşılaştırır ve tekrar eden kimlikleri reddeder. Eğitimdeki 100
görüntü arşivde kalır. Testte yalnızca dosya bütünlüğü, boyut ve biçim
kontrol edilir. Görsel inceleme ve parametre seçimi ayar grubuna aittir.

Aynı kimlik için `raw/<kimlik>.tif` özgün görüntü, `reference/<kimlik>.png`
tek kanallı 16 bit nesne haritasıdır. [Yazarın çözümleme örneğine](https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075)
uygun olarak RGB'nin kırmızı kanalında (OpenCV BGR dizisinde 2) aynı
değerdeki 8-komşulu bölgeler etiketlenir. Sıfır arka plandır. Bitişik
farklı renkler ile kopuk aynı renkler ayrı pozitif kimlikler alır.
Kimlikler yalnızca görüntü içinde anlamlıdır.

```python
from cellvision.dataset import read_pair, sample_ids
from cellvision.preprocessing import preprocess

image, reference = read_pair(sample_ids("tune")[0])
mask = preprocess(image).mask
```

Referans yalnız kontrol ve değerlendirmeye girer. Ham veriler, referanslar
ve `processed/` Git dışındadır. [Kontrol panosu](../results/on_isleme.png)
ilk üç ayar görüntüsünden üretilir.
