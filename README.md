# CellVision

**[CellVision.ipynb dosyasını aç](CellVision.ipynb)** · 01–04 aşamalarının Türkçe açıklamaları, kaynak kodları, görselleri ve testleri.

Dijital Görüntü Çözümleme final projesi. Mikroskop görüntülerinde çekirdekleri ayırıp saymak için bağlı bileşen analizi ile Watershed yöntemini karşılaştırır.

**Araştırma sorusu** — Temas eden çekirdeklerde Watershed, aynı ön plan maskesi üzerinden yapılan bağlı bileşen sayımının hatasını azaltıyor mu?

## Jupyter ile sunum

GitHub üzerinde kaydedilmiş çıktıları inceleyebilirsin. Hücreleri çalıştırmak için
Notebook’u Jupyter ile açıp **Shift + Enter** kullan. Algoritmalar hücrelerin
içindedir. Sunum için Python modüllerini ayrıca açman gerekmez.

Python 3.13 sanal ortamında aşağıdaki kurulumdan sonra Jupyter ortamın yoksa
`python -m pip install jupyterlab` ve `python -m jupyterlab CellVision.ipynb`
komutlarını kullan. İlk çalıştırmada curl ve internet gerekir. Sunum öncesinde
arşivlerin hazır olduğundan emin olmak için çekirdeği yeniden başlatıp tüm hücreleri çalıştır.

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

### Ayar grubundan görsel kontrol

Her satır aynı görüntünün merkezinden 240×240 piksel gösterir. Son sütunda
yeşil alan üretilen maskeyi, pembe çizgi referans sınırlarını gösterir.
Kırpma yalnızca gösterim içindir.

![Üç ayar görüntüsünün ön işleme adımları](results/on_isleme.png)

- [Veri kaynağı, lisans ve bölümler](data/README.md)

## 02 · Segmentasyon ve sayım

01 kurulumundan sonra aynı ortamda karşılaştırma görselini yeniden üretin.

```sh
PYTHONPATH=src python -m cellvision.segmentation_preview
```

Ortak API'yi bir OpenCV görüntüsüyle kullanmak için aşağıdaki örneği çalıştırın.

```python
from cellvision.dataset import read_pair, sample_ids
from cellvision.preprocessing import preprocess
from cellvision.segmentation import connected_components, watershed

image, _ = read_pair(sample_ids("tune")[0])
mask = preprocess(image).mask
for method in (connected_components, watershed):
    result = method(mask)
    print(method.__name__, result.count, result.areas)
```

Her iki yöntem de 2 boyutlu uint8 (0/255) maske alır. `labels` aynı boyutta
int32 dizidir. Arka plan 0, nesneler 1 ile `count` arasında numaralıdır.
`areas[i - 1]`, i etiketli nesnenin piksel sayısıdır. Boş ön planda sayı 0,
alan dizisi boştur. Küçük bölgeler ve kenara değen nesneler de sayılır.

- **CC (8)** köşeden temas dahil her bağlı bölgeye bir etiket verir.
- **Watershed** sıfır çerçeveli maskenin Öklid mesafe haritasını Gauss
  filtresiyle yumuşatır (9×9, σ=2). Yerel tepeleri işaret olarak kullanır.
  Varsayılan `peak_radius=10` pikseldir. Yarıçap büyüdükçe yakın tepeler
  bastırılabilir, küçüldükçe tek çekirdekte birden çok tepe kalabilir.
  Sıfır veya tek işaretli bileşenler korunur. Diğerlerinde negatif mesafe
  yüzeyi öncelik kuyruğuyla doldurulur. Eşit seviyede kuyruk sırası belirleyicidir.

![Ayar grubunda gri görüntü, bağlı bileşenler, Watershed ve referans](results/segmentasyon.png)

Sayılar 520×696 görüntünün tamamına aittir. Panel merkezdeki 240×240 pikseli
gösterir. Sarı çizgiler etiket sınırlarıdır. Referans yalnızca son sütunda kullanılır.

| Ayar görüntüsü | CC (8) | Watershed |
|---|---:|---:|
| A02_s1 | 91 | 103 |
| B04_s4 | 86 | 95 |
| B12_s2 | 98 | 112 |

A02_s1 merkezinin altındaki çift ve B12_s2 sağındaki bitişik çiftler ayrıldı.
B04_s4 sol üstteki delikli çekirdek ise referansta tekken Watershed ile ikiye
bölündü. Sayının artması tek başına doğruluk göstergesi değildir. Her iki
yöntem de ön planı aynen koruduğundan ikili IoU ve Dice aynı olacaktır.

## 03 · Başarı ölçümü ve deneyler

01 kurulumundan sonra depo kökünde çalıştırın.

```sh
PYTHONPATH=src python -m cellvision.experiment
```

[50 görüntünün sonuçları](results/test.csv) · [Yöntem ortalamaları](results/ozet.csv)

| Yöntem | Referans | Tahmin | Mutlak hata (MAE) | IoU | Dice | ms/görüntü |
|---|---:|---:|---:|---:|---:|---:|
| CC (8) | 114,40 | 90,04 | 24,36 | 0,9261 | 0,9616 | 1,68 |
| Watershed | 114,40 | 105,66 | 8,86 | 0,9261 | 0,9616 | 47,37 |

**Watershed 50 görüntünün tamamında sayım hatasını azalttı.** Ortalama düşüş
15,50 çekirdek (%63,6). Toplam 5.720 referansa karşı CC 4.502, Watershed
5.283 nesne saydı. Her görüntü eşit ağırlıklı. MAE, görüntü başına
|tahmin − referans| değerlerinin ortalamasıdır. Fazla ve eksik sayımlar
aynı görüntüde birbirini dengeleyebilir. Test tüm görüntüyü kapsar,
yalnız temas eden çiftlerin ayrılma oranını ölçmez.

Resmî test listesindeki tam kimlikler kullanılır (P07_s8 iki farklı dosyada geçer).
01–02 ayarları sabittir, tepe yarıçapı 10 pikseldir. Her görüntü bir kez ön
işlenir. Referans yalnız değerlendirmede kullanılır. Her farklı pozitif
etiket bir nesnedir. İki yöntemin pozitif piksellerinin giriş maskesiyle
eşleştiği her görüntüde denetlenir. Bu nedenle referansla kesişim ve birleşim
aynıdır. IoU kesişim / birleşim, Dice ise 2 × kesişim / alanlar toplamıdır.
İki ön plan da boşsa ikisi de 1 kabul edilir.

Süreler Python 3.13 ve OpenCV 4.12 ile kaydedilen yerel ölçümlerdir.
Her maskede yöntem başına bir ısınma sonrası dört çağrının medyanı alınır,
başlayan yöntem dönüşümlü değişir. Etiketleme, sayım ve alan hesabı dahildir.
Okuma, ön işleme, değerlendirme ve grafik üretimi hariçtir. Yeniden çalıştırma
CSV ve grafikleri günceller. Süreler ortama ve yüke göre değişir.

![CC hatasına göre sıralanmış 50 görüntüde mavi CC ve turuncu Watershed mutlak hataları](results/hatalar.png)

### A12_s7 neden zor?

En yüksek Watershed hatasında 69 referansa karşı CC 19, Watershed 22 nesne
buldu. IoU 0,916 olmasına rağmen mutlak hatalar 50 ve 47. Referansların
68’i ön planla kesişiyor. Her birini en çok ortak pikseli olan pozitif
Watershed etiketine atayınca dokuzu aynı etikette toplanıyor. Merkezdeki
küme iki yöntemde de birleşik kalmış. Bu inceleme birleşmeyi gösteriyor,
47 sayımlık farkın tamamını tek başına açıklamıyor.

![A12_s7 merkezdeki kümenin soldan sağa CC, Watershed ve referans sınırları](results/hata_ornegi.png)

## 04 · Arayüz ve Jupyter demosu

Ana teslim [CellVision.ipynb](CellVision.ipynb). Tüm hücreleri bir kez çalıştırdıktan
sonra 27. adımda `ornek` değerini 1, 2 veya 3 yaparak A02_s1, B04_s4 veya B12_s2
görüntüsünü seç. Kendi görüntün için aynı hücrede `dosya = "hucre.tif"` gibi
bir yol ver. 27–30. adımları yeniden çalıştır. Örneklere dönmek için `dosya = ""`
yaz. Notebook proje modüllerini veya Streamlit’i içe aktarmaz.

Tarayıcı demosu için 01 kurulumundan sonra depo kökünde çalıştır.
Mevcut sanal ortamı kullanıyorsan yeni bağımlılıkları da kur.

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m streamlit run app/main.py --server.address=127.0.0.1
```

Terminaldeki yerel adresi aç. **Örnek seç** ile üç ayar görüntüsünden birini
incele veya **Dosya yükle** ile kendi görüntünü aç. Yüklemeler diske kaydedilmez.
Tek kareli PNG, JPEG veya TIFF kullan (8 ya da 16 bit, en fazla 10 MB,
4 milyon piksel ve kenar başına 8192 piksel). Çok sayfalı TIFF'ten önce
inceleyeceğin kareyi ayrı kaydet. Sabit yoğunlukta iki yöntem de 0 döndürür.

Sarı çizgiler nesne etiketlerinin sınırlarıdır. Ön işleme sırasını gri tonlardan
son maskeye kadar izle. 16 bit gri önizlemede parlaklık aralığı ekrana uyarlanır.
Referans yalnız örneklerin değerlendirmesinde kullanılır. Aynı TIFF'i yüklesen bile
yalnız tahminleri görürsün. Örneğin B04_s4 için sayılar 86 ve 95'tir.
OpenCV 5 bazı TIFF üstverileri için uyarı yazabilir.

## İki formatı birlikte güncelleme

Algoritmaları `src/cellvision/` altında, açıklama ve sunum akışını
`tools/build_notebook.py` içinde düzenle. Yeni modülleri ve testleri de
üreticiye ekle. Üretim işlemi Notebook’taki elle yapılan değişikliklerin üzerine yazar.
Depo kökünde Jupyter bulunan bir ortamda sırayla çalıştır.

```sh
python tools/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.record_timing=False CellVision.ipynb
PYTHONPATH=src python -m unittest discover -s tests -v
```

Son kontrol Notebook hücrelerinin kaynaklarla eşleşmesini ve kayıtlı çıktıların bulunmasını denetler.
