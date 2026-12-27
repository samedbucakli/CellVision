# CellVision

**[CellVision.ipynb dosyasını aç](CellVision.ipynb)** · 01–04 aşamalarının kaynak kodları, görselleri ve deneyleri.

Dijital Görüntü Çözümleme final projesi. Mikroskop görüntülerinde çekirdekleri ayırıp saymak için bağlı bileşen analizi ile Watershed yöntemini karşılaştırır.

**Araştırma sorusu** — Temas eden çekirdeklerde Watershed, aynı ön plan maskesi üzerinden yapılan bağlı bileşen sayımının hatasını azaltıyor mu?

## Jupyter ile sunum

Sunum 18 kod hücresinden oluşur. GitHub'da kayıtlı
çıktıları inceleyebilir veya depoyu indirip klasörün içinde şu komutlarla çalıştırabilirsin.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab CellVision.ipynb
```

Windows PowerShell'de ilk iki komut yerine `py -3.13 -m venv .venv` ve
`.venv\Scripts\Activate.ps1` kullan.

1. İlk çalıştırmada internet bağlantısı, yazılabilir bir klasör ve `curl` gerekir.
   [Veri arşivleri](data/README.md) yaklaşık 81 MB yer kaplar.
2. Jupyter'de çekirdeği yeniden başlatıp tüm hücreleri sırayla çalıştır.
   15. hücre 50 test görüntüsünü işler. 16. hücre ortalamaları ve en büyük hatayı gösterir.
3. Sunumda **Shift + Enter** ile adım adım ilerle. Arşivler
   `data/raw/bbbc039/` altında durduğu sürece tekrar indirilmez.
4. Canlı karşılaştırma için [04 bölümündeki](#canli-demo) örnek seçimini kullan.

## 01 · Veri ve ön işleme

[BBBC039 v1](https://bbbc.broadinstitute.org/BBBC039) (CC0) görüntülerinde önce gri tonlara geçilir.
Görüntü kenarlarındaki piksellerin ortanca değeri Otsu eşiğini aşıyorsa
arka plan açık kabul edilir ve parlaklık ters çevrilir. Kenarları çekirdekler
kapladığında veya aydınlatma düzensiz olduğunda bu tahmin yanılabilir.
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

Her iki yöntem aynı ikili maskeyi kullanır. Arka plan 0, çekirdekler pozitif
tam sayılarla etiketlenir. Küçük bölgeler ve kenara değen nesneler de sayılır.

- **Bağlı bileşenler (CC)** köşeden temas dahil her bağlantılı bölgeyi tek nesne sayar.
- **Watershed** her bölgedeki en büyük iç mesafeyi yaklaşık yarıçap olarak alır.
  3 pikselden küçük ölçümleri dışarıda bırakır. Kalanların ortancasının %70’ini
  en yakın tam sayıya yuvarlar ve 2–40 piksel arasında tutar. Ölçüm yoksa 2 kullanır.
  Bu değer görüntü genelinde yerel tepelerin aranacağı yarıçaptır.
  Yumuşatılmış mesafe haritasındaki tepelerden başlayarak bölgeleri doldurur.
  Yakın tepeler tek nesnede fazla bölünmeye, geniş arama alanı eksik sayıma yol açabilir.

![Gri görüntü, bağlı bileşenler, Watershed ve referans](results/segmentasyon.png)

Paneller merkezden 240×240 piksel, sayımlar görüntünün tamamını gösterir.

## 03 · Başarı ölçümü ve deneyler

[50 görüntünün eski ve yeni sayımları](results/test.csv) · [Yeni ortalamalar](results/ozet.csv)

| Yöntem | Ortalama sayım | Ortalama mutlak hata | IoU | Dice |
|---|---:|---:|---:|---:|
| Bağlı bileşenler | 90,04 | 24,36 | 0,9261 | 0,9616 |
| Watershed, sabit 10 piksel | 105,66 | 8,86 | 0,9261 | 0,9616 |
| Watershed, otomatik 6–9 piksel | 107,38 | 7,54 | 0,9261 | 0,9616 |

Referans ortalaması 114,40. Her görüntü için tahminle referans arasındaki
mutlak fark alınır ve 50 farkın ortalaması hesaplanır. Otomatik yarıçapla
Watershed hatası önceki sürüme göre %14,9 azaldı. 33 görüntüde hata azaldı,
13’ünde değişmedi, 4’ünde arttı. Eski sayımlar 01b77a3 sürümünden alınmıştır.
Yeni Watershed, 49 görüntüde bağlı bileşenlerden daha düşük hata verdi.

IoU ve Dice ön planın referansla örtüşmesini ölçer. İki yöntem aynı pikselleri
farklı nesnelere ayırdığı için bu değerler aynıdır. Referans yalnızca değerlendirmede
kullanılır. Süreler tek çağrının milisaniye cinsinden ölçümüdür. Okuma, ortak
ön işleme ve puanlama hariçtir. Önceki sürümün zamanlama yöntemi farklıdır.

50 test görüntüsünün parlaklığı ters çevrildiğinde yeni sürüm aynı maskeleri
ve sayımları verdi. Bu kontrol farklı hücre türlerine genelleme başarısını ölçmez.

![CC hatasına göre sıralanmış 50 görüntüde mavi CC ve turuncu Watershed mutlak hataları](results/hatalar.png)

### A12_s7 neden zor?

En yüksek Watershed hatasında 69 referansa karşı CC 19, Watershed 22 nesne
buldu. IoU 0,916 olmasına rağmen mutlak hatalar 50 ve 47. Referansların
68’i ön planla kesişiyor. Her birini en çok ortak pikseli olan pozitif
Watershed etiketine atayınca dokuzu aynı etikette toplanıyor. Merkezdeki
küme iki yöntemde de birleşik kalmış. Bu inceleme birleşmeyi gösteriyor,
47 sayımlık farkın tamamını tek başına açıklamıyor.

![A12_s7 merkezdeki kümenin soldan sağa CC, Watershed ve referans sınırları](results/hata_ornegi.png)

<a id="canli-demo"></a>

## 04 · Jupyter ile canlı demo

İlk çalıştırmadan sonra yalnızca son hücreyi düzenleyip Shift + Enter ile çalıştır.

```python
dosya = "hucre.tif"
ornek = 1
zemin = "otomatik"
demo(dosya, ornek, zemin)
```

Dosyayı Notebook ile aynı klasöre koy veya tam yolunu ver. Zemin tahmini
yanlışsa `"açık"` ya da `"koyu"` seç. `dosya = ""` ile örneklere dön.
`ornek` için 1, 2, 3 değerleri sırasıyla A02_s1, B04_s4, B12_s2 görüntülerini seçer.
Harici dosyada referans olmadığı için yalnızca tahminler gösterilir.

Tek kareli PNG, JPEG veya TIFF kullan. Sınırlar 8 veya 16 bit, 10 MB,
4 milyon piksel ve kenar başına 8192 pikseldir.
