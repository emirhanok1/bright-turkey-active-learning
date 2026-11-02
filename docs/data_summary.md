# Veri özeti (F1 veri pilotu)

**Tarih:** 1 Kasım 2026
**Kaynak:** BRIGHT, Zenodo [10.5281/zenodo.20072020](https://doi.org/10.5281/zenodo.20072020), sürüm 2.4 (8 Mayıs 2026). 1 Kasım'da kaydın en güncel sürümü olduğu kontrol edildi.

Sayıların hepsi `scripts/count_labels.py` ve `scripts/make_split.py` çıktılarından alındı (Bölüm 7).

---

## 1. İndirilen dosyalar

| Dosya | Boyut | MD5 (Zenodo ile aynı) | İçerik |
|---|---|---|---|
| `cvprw26_trainval_instance_labels.zip` | 31,2 MB | `b8b7e8202856966d0f4ff0e3b3aa9b77` | Karo başına bir COCO JSON, 3.029 karo, 11 olay |
| `target.zip` | 47,6 MB | `d7f48f686e0b01772949c1b5e56e3146` | Piksel etiketleri (GeoTIFF), 4.246 karo, 14 olay |

- Görüntüler (`pre-event.zip` 8,0 GB, `post-event.zip` 3,3 GB) F1'de gerekmedi, çünkü karoların konum bilgisi etiket dosyalarında var. Görüntüler F2'de Kaggle'a yüklenir.
- **Lisans:** Zenodo kaydına göre etiketler, olayın optik görüntüsüyle aynı lisansı taşır. Türkiye'nin optik görüntüsü Maxar Open Data'dan geliyor, yani CC BY-NC 4.0.

## 2. Etiket biçimi ve sınıf kodları

- **Instance etiketi:**
  - Her karonun kendi JSON'u var; her bina tek bir poligon. Türkiye'de çoklu poligon ve RLE yok.
  - Karolar 1024×1024 piksel.
  - `images[0].geo_reference` alanında EPSG kodu, sol üst köşenin koordinatı ve piksel boyu yazılı. Türkiye'de EPSG 32637 (UTM 37N).
  - Dikkat: `origin_lon` ve `origin_lat` adlarına rağmen değerler derece değil, UTM doğu/kuzey koordinatı (metre).
- **Sınıf kodları:** Piksel etiketi ve instance `category_id` aynı kodları kullanıyor. Dönüşüm gerekmiyor.

| Kod | Anlam | Piksel etiketinde | Instance'ta |
|---|---|---|---|
| 0 | arka plan | var | yok |
| 1 | hasarsız | var | `intact` |
| 2 | hasarlı | var | `damaged` |
| 3 | yıkılmış | var | `destroyed` |

- **Doğrulama:**
  - Türkiye'nin 1.001 karosunda piksel değerleri yalnız 0–3.
  - Bina poligonu ile ayak izindeki piksellerin çoğunluk sınıfı, en az bir pikseli olan 119.398 binanın %99,97'sinde aynı.
  - GeoTIFF'teki konum bilgisi 1.001 karonun hepsinde JSON'daki değerle aynı.
- **Eğitimde:** etiketi açılmamış binanın pikselleri 255 (yok say) olur (ROADMAP Bölüm 5).

## 3. Sayımlar

### Türkiye: iddia doğrulandı
| | Karo | Bina | Hasarsız | Hasarlı | Yıkılmış |
|---|---|---|---|---|---|
| Sayım (instance sürümü) | 1.001 | 119.714 | 114.777 | 3.080 | 1.857 |
| ROADMAP'teki iddia | 1.001 | 119.714 | 114.777 | 3.080 | 1.857 |

**113 karoluk fark.** Makaledeki 1.114 karo ile 1.001 arasındaki fark doğrulandı.
- BRIGHT GitHub deposundaki listeler:
  - [`cvprw26/data/splits/`](https://github.com/ChenHongruixuan/BRIGHT/tree/master/cvprw26/data/splits): Türkiye'de eğitim 777, doğrulama 224, holdout 113 karo.
  - [`bda_benchmark/dataset/splitname/standard_ML/`](https://github.com/ChenHongruixuan/BRIGHT/tree/master/bda_benchmark/dataset/splitname/standard_ML): eğitim 777, doğrulama 113, test 224 karo.
- Holdout'taki 113 karo, `standard_ML` doğrulama listesiyle birebir aynı.
- Instance etiketleri yalnız eğitim ve doğrulama karolarını kapsıyor (777 + 224 = 1.001).
- Holdout karolarının piksel etiketi `target.zip`'te var (Türkiye'de 1.114 karo), instance etiketi yok. Bina birimi instance etiketinden geldiği için bu 113 karo deneye girmez.

### Türkiye: yerleşimler
Karolar yedi ayrı kümede toplanıyor. En yakın iki küme Osmaniye ile İslahiye; aralarında 29,1 km var. Küme adları, küme merkezinin OpenStreetMap ters coğrafi kodlamasıyla doğrulandı.

| Yerleşim (il) | Piksel (m) | Karo | Hasarsız | Hasarlı | Yıkılmış |
|---|---|---|---|---|---|
| Antakya (Hatay) | 0,3052 | 114 | 10.264 | 1.487 | 735 |
| Adıyaman | 0,3071 | 158 | 16.132 | 454 | 403 |
| Kahramanmaraş | 0,3127 | 142 | 20.904 | 288 | 304 |
| Malatya | 0,3052 | 152 | 18.391 | 512 | 202 |
| İslahiye (Gaziantep) | 0,3052 | 114 | 5.889 | 281 | 135 |
| Osmaniye | 0,3052 | 160 | 20.933 | 57 | 76 |
| Gaziantep | 0,3500 | 161 | 22.264 | 1 | 2 |

Yıkılmış binaların %40'ı Antakya'da. Gaziantep'te ise neredeyse hiç hasar yok.

### Kaynak olaylar (RQ2 havuzları, instance etiketleri)
| Havuz | Olaylar | Karo | Hasarsız | Hasarlı | Yıkılmış | Toplam |
|---|---|---|---|---|---|---|
| Deprem (Türkiye hariç) | Haiti, Fas, Noto | 641 | 27.169 | 451 | 807 | 28.427 |
| Deprem dışı | Bata, Beyrut, Kongo, Hawaii, La Palma, Libya, Marshall | 1.387 | 82.149 | 4.365 | 10.321 | 96.835 |

- Deprem havuzundaki 807 yıkılmış binanın 791'i Noto'da. Haiti'de 9, Fas'ta 7 var.
- Olay bazındaki tablo `outputs/f1/events.csv` dosyasında.
- Meksika, Myanmar ve Ukrayna'nın instance etiketi yok; bu olayların optik görüntüsü ayrıca indiriliyor. Piksel etiketleri `target.zip`'te var.

## 4. Bina birimi kararları

1. **Birim:** Karo içindeki bir instance poligonu.
   - Karo sınırında bölünen bir binanın parçaları ayrı örnek sayılır. Bu, BRIGHT'ın sayımıyla tutarlı.
   - Komşu karonun olduğu bir kenara değen bina: 18.474 (%15,4). Yıkılmışlarda bu sayı 359 (%19,3), çünkü yıkılmış binalar daha büyük.
   - Bölünmüş bir bina aday havuzu ile test arasında paylaşılamaz (tampon kuralı, Bölüm 5).
2. **Rasterleştirme:** Merkezi poligonun içinde kalan piksel binaya aittir (rasterio'nun `all_touched=False` kuralı).
   - Sınır pikselini de boyayan yöntem, ortak duvarlı iki binaya aynı pikseli veriyor. İlk denemede binaların %63'ü bu yüzden "çakışık" görünüyordu.
3. **Çakışan ayak izleri:** 12.837 bina (%10,7) başka bir binayla en az bir piksel paylaşıyor.
   - 10.148'inde çakışma ayak izinin en çok %2'si; bunlar duvar şeritleri.
   - 2.197 binanın ayak izinin %90'dan fazlası başka bir binanın içinde (iç içe poligon).
   - Farklı sınıftan bir binayla çakışan: 450 bina, 68.545 piksel.
   - **P0 eğitim maskesi için öneri (F3'te protokole yazılır):** Pikseli kapsayan, etiketi açılmış binalar tek bir sınıfta birleşiyorsa piksel o sınıfı alır, aksi halde 255 olur. Etiketsiz binalar bu kararı değiştirmez.
   - Bina düzeyi tahminde her bina kendi ayak izinin bütün piksellerinde ortalanır.
4. **Çok küçük binalar:**
   - 316 binanın merkez kuralıyla hiç pikseli yok (304 hasarsız, 6 hasarlı, 6 yıkılmış). Bunlar ne aday havuzuna ne teste girer.
   - Alan eşiği konmadı. 10 m²'den küçük 936 bina (%0,8) en az bir pikseli olduğu sürece deneyde kalır.
   - Medyan alan: hasarsız 169,8 m², hasarlı 264,1 m², yıkılmış 345,8 m².
   - En az bir pikseli olan binalara aşağıda "geçerli bina" deniyor (119.398 bina).

## 5. Coğrafi bölme

![Blok haritası](img/block_map.png)

- **Bloklar:** Her yerleşimin karo ızgarasında 3×3 karo. Blok kenarı, piksel boyuna göre 0,94–1,08 km. Toplam 172 blok.
- **Test adayı:** En az 100 geçerli binası olan bloklar (137 blok). Şehir kenarındaki küçük parçalar her zaman aday havuzunda kalır.
- **Seçim:**
  - Her yerleşimde test adayı bloklar yıkılmış oranına göre büyükten küçüğe sıralanır (eşitlikte rastgele).
  - Ardışık dörtlü gruplara ayrılır; her gruptan rastgele bir blok test olur. Eksik son gruptan, grup boyu ÷ 4 olasılıkla bir blok seçilir.
  - **Kabul koşulları:** testte en az 300 yıkılmış; yıkılmış içeren en az 15 test bloğu; en az 2 yerleşim; testin geçerli bina payı ve yıkılmış payı %20–30 arasında.
  - Koşulları sağlayan ilk tohum kullanılır. İlk tohum (0) koşulları doğrudan sağladı.
- **Tampon:** Bir aday binası iki durumda tampona alınır ve deneyde hiç kullanılmaz:
  - merkezi bir test karosuna 100 m'den yakınsa,
  - bir test karosuyla ortak kenara değiyorsa.

  Test tarafından bina çıkarılmaz.

### Sonuç
| Bölme | Hasarsız | Hasarlı | Yıkılmış | Toplam |
|---|---|---|---|---|
| Aday havuzu (P) | 81.290 | 2.099 | 1.279 | **84.668** |
| Test (T) | 25.105 | 771 | 450 | 26.326 |
| Tampon | 8.078 | 204 | 122 | 8.404 |
| Hiç pikseli yok | 304 | 6 | 6 | 316 |
| **Toplam** | 114.777 | 3.080 | 1.857 | 119.714 |

- **Etiket bütçesi:** N_P = 84.668, yani %1 = 847 bina, %5 = 4.233 bina.
- **Soğuk başlangıç:** Havuzda yıkılmış oranı %1,51. %1'lik başlangıç kümesinde yaklaşık 13 yıkılmış bina beklenir.
- **Test:** 220 karo, 34 blok, yedi yerleşimin hepsinden 3–6 blok. Yıkılmış oranı %1,71.
- Yerleşim × bölme kırılımı `outputs/f1/make_split_log.txt` dosyasında.

### Yeterlilik (ROADMAP Bölüm 6)
| Ölçüt | Hedef | Sonuç |
|---|---|---|
| Testte yıkılmış bina | ≥ 300 | 450 ✓ (recall %50 civarındaysa binom güven aralığı yaklaşık ±4,6 puan) |
| Bağımsız test bloğu | ≥ 15 | 34 blok; yıkılmış içeren 23 ✓ |
| Testteki yerleşim | ≥ 2 | 7 ✓ |

### Manifest
`splits/split_manifest.csv` (1.001 satır, karo başına bir satır). Sütunlar:
- `tile`, `city`, `block`
- `split`: `pool` (aday havuzu) ya da `test`
- `buffer_ann_ids`: o karoda tampona alınan binaların `ann_id` listesi, `;` ile ayrılmış
- `zero_pixel_ann_ids`: hiç pikseli olmayan binalar

SHA-256 özeti `splits/split_manifest.sha256` dosyasında: `a49933c57b76d3c3805954d74867b2b700c6c67b7e3aaf8cd82f5f8690db5475`. Satır sonları `.gitattributes` ile sabitlendi. (2 Kasım'da sütun adları İngilizceye çevrildi; karo ataması ilk sürümle aynı, ilk sürümün özeti `22651d3e…` idi.)

## 6. Planla farklar ve dikkat edilecekler

- **Blok ölçütü sıkılaştırıldı.** ROADMAP "en az 15 bağımsız test bloğu" diyor. Yıkılmış recall'a yalnız yıkılmış içeren bloklar katkı verdiği için koşul "yıkılmış içeren en az 15 blok" olarak uygulandı.
- **Blok boyu ve tampon genişliği planda sabit değildi.** Seçim gerekçeleri:
  - 4×4 karoluk bloklarla yıkılmış içeren test bloğu sayısı 15–16'da, yani sınırda kalıyordu.
  - 3×3 blokla bu sayı 23 ve ilk tohum yetiyor; bölme koşul aranarak seçilmiş bir çekiliş olmuyor.
  - Test karolarına komşu bütün karoları dışlayan bir tampon, 4×4 bloklu denemede havuzdan yaklaşık 25 bin binayı ve 400'den fazla yıkılmışı atıyordu. 100 m'lik tampon 8.404 binayı ve 122 yıkılmışı atıyor. Bu mesafe, büyük binaların boyunu rahatça aşıyor (p99 alanı 1.218 m², yaklaşık 35 m × 35 m).
- **Bitişik test blokları bağımsız değil.**
  - Örneğin Kahramanmaraş'taki dört test bloğu kenardan ya da köşeden birbirine değiyor.
  - Testteki 450 yıkılmışın %40'ı iki blokta: `malatya_0301`'de 93, `kahramanmaras_0202`'de 87.
  - Blok bootstrap bu yüzden güven aralığını olduğundan dar gösterebilir. F3'te 2×2 blok birleştirilerek (≈2 km) bootstrap duyarlılık analizi olarak tekrarlanır (ROADMAP F3).
- **Gaziantep'te hasar yok denecek kadar az.** Aday havuzunun %19,3'ü Gaziantep'te. Rastgele seçim bütçenin yaklaşık beşte birini bu binalara harcar. Bu, gerçek bir afet alanının yapısı olduğu için veri ayıklanmadı. 34 test bloğunun 11'inde yıkılmış bina yok.
- **Bölünmüş binalar** iki ayrı örnek sayıldığından, bir binanın iki parçası iki ayrı sorgu gerektirir. Durum bütün kollar için aynı.

## 7. Yeniden üretme

Ortam: Python 3.11.9, numpy 2.4.4, pandas 3.0.2, matplotlib 3.10.9, Pillow 12.2.0. Komutlar repo kökünden çalıştırılır; `data/` ve `outputs/` git'e girmez.

```bash
mkdir -p data/raw/zenodo_20072020/instance_labels data/raw/zenodo_20072020/target
curl -L -C - -o data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip \
  "https://zenodo.org/records/20072020/files/cvprw26_trainval_instance_labels.zip?download=1"
curl -L -C - -o data/raw/zenodo_20072020/target/target.zip \
  "https://zenodo.org/records/20072020/files/target.zip?download=1"
md5sum data/raw/zenodo_20072020/*/*.zip   # Bölüm 1'deki değerlerle karşılaştır

# Sayım (yaklaşık 1 dakika). İndirilen veriye dokunduğu için -I ile.
python -I scripts/count_labels.py \
  --instance-zip data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip \
  --target-zip data/raw/zenodo_20072020/target/target.zip --out outputs/f1

# Bölme, manifest ve harita. Yalnız türetilmiş CSV'leri okur.
python scripts/make_split.py --counts outputs/f1
cd splits && sha256sum -c split_manifest.sha256
```
