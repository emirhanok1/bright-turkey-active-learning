# F2 · Hesaplama pilotu: sonuçlar

**Tarih:** 2–3 Kasım 2026. **Kod:** commit `f5bef77`, BRIGHT `5926914`. **Manifest SHA-256:** `a49933c5…5475`.

**Kaynak:**
- Kaggle pilot notebook'u (`notebookd223e37c81`, 2. sürüm): `f2_results.json` ve bina düzeyi tahmin CSV'leri.
- Devam testi notebook'u: `resume_check.json`.

Bu dosyalar Kaggle çıktısında duruyor, repoya girmiyor. Tahmin CSV'leri etiketlerden türetildiği için dışarıda tutuluyor.

## 1. Ortam
- Kaggle GPU imajı (`gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda…`), Python 3.13.15, torch 2.11.0+cu128, torchvision 0.26.0+cu128, CUDA 12.8, cuDNN 9.19.
- 2× Tesla T4 (15,6 GB), 4 CPU, `/dev/shm` 15 GB.
- Veri: özel Kaggle veri seti `bright-v24-turkey-noto` (F2 veri hazırlama, `PROGRESS.md`).

## 2. Makalenin yeniden üretimi (zero-shot, Türkiye, 1.114 karo)
Protokol: tam karo, TTA yok, hasar çıkışının argmax'ı, arka plan dahil 4 sınıfın ortalaması (tek havuzlanmış karışıklık matrisi).

| Model | mIoU (makale, Tablo 10) | IoU: arka plan / hasarsız / hasarlı / yıkılmış | mIoU: aday havuzu / test |
|---|---|---|---|
| DamageFormer | **37,20 (37,20)** | 90,54 / 54,58 / 3,31 / 0,37 | 37,10 / 37,67 |
| U-Net | **37,82 (37,82)** | 87,31 / 62,60 / 0,47 / 0,90 | 38,05 / 37,40 |

- İki model de makaleyle iki ondalığa kadar aynı. Veri, model kurulumu ve metrik kodu doğru.
- Aday havuzu ile testin mIoU'su birbirine yakın. Bölme, test bölgesini belirgin biçimde kolay ya da zor yapmıyor.
- Makalenin mIoU'su büyük ölçüde arka plan ve hasarsız sınıflardan geliyor. Yıkılmış IoU'su %1'in altında.

## 3. Bina düzeyi, bizim test bölmemiz (26.326 bina)
Bina sınıfı: ayak izi içinde arka plan dışı üç olasılığın ortalamasının en büyüğü (ROADMAP Bölüm 5).

| Model | Recall: hasarsız / hasarlı / yıkılmış | F1: hasarsız / hasarlı / yıkılmış | Makro F1 |
|---|---|---|---|
| DamageFormer | 0,773 / 0,281 / **0,007** (3/450) | 0,856 / 0,064 / 0,013 | 0,311 |
| U-Net | 0,989 / 0,001 / **0,004** (2/450) | 0,971 / 0,002 / 0,006 | 0,326 |

Karışıklık matrisleri (satır gerçek, sütun tahmin; hasarsız / hasarlı / yıkılmış):

| Gerçek | DamageFormer | U-Net |
|---|---|---|
| Hasarsız (25.105) | 19.412 / 5.673 / 20 | 24.825 / 104 / 176 |
| Hasarlı (771) | 553 / 217 / 1 | 766 / 1 / 4 |
| Yıkılmış (450) | 298 / 149 / 3 | 446 / 2 / 2 |

- Türkiye'den etiket görmemiş hazır modeller yıkılmış binaları neredeyse hiç bulamıyor. Bu, RQ1'in sıfır noktası ve az etiketle uyarlamanın gerekçesi.
- DamageFormer, yıkılmış binaların üçte birini (149/450) "hasarlı" olarak görüyor; hasar sinyalini yakalıyor ama sınıfı karıştırıyor. U-Net neredeyse her binaya "hasarsız" diyor.
- **Soğuk başlangıç için anlamı:** Modelin yıkılmış olasılıkları başta çok düşük. Entropi sıralaması ilk turda yıkılmış binaları öne çıkarmayabilir. Hibrit kol tetik eşikleri (ROADMAP Bölüm 4) F3'te bu bilgiyle yazılır.

## 4. Tahmin süresi (tam karo, 1024×1024)
"GPU" süresi ileri geçiş, softmax ve CPU'ya aktarımı kapsar; veri okuma ve bina metrikleri dahil değil. "Duvar" süresi her şeyi kapsar.

| Model | fp32 GPU (sn/karo) | fp16 GPU (sn/karo) | fp32 duvar, 1.114 karo | fp16'nın fp32 ile bina etiketi uyumu (100 havuz karosu) |
|---|---|---|---|---|
| DamageFormer | 0,527 | 0,205 (2,6×) | 812 sn | %99,95 |
| U-Net | 0,371 | 0,148 (2,5×) | 504 sn | %100 |

**Aday havuzunun tamamında bir tahmin geçişi (781 karo):**
- DamageFormer: GPU süresi fp32'de 411 sn, fp16'da yaklaşık 160 sn (781 × 0,205).
- U-Net: GPU süresi fp32'de 290 sn, fp16'da yaklaşık 116 sn.
- fp16 duvar süresi ölçülmedi; fp32'de duvar süresi GPU süresinin yaklaşık 1,4 katı (DamageFormer) ve 1,2 katı (U-Net).

## 5. Eğitim adımı (crop 640, AdamW, BRIGHT kaybı)
Ölçüm: 5 ısınma adımından sonra 20 adım. Rastgele kırpıntılar, GPU'daki 8 karodan alındı; veri okuma süresi dahil değil.

| Model | Batch | fp32: sn/iter, en yüksek bellek | fp16: sn/iter, en yüksek bellek |
|---|---|---|---|
| DamageFormer | 16, 8 | bellek yetmedi | bellek yetmedi |
| DamageFormer | 4 | 2,72 sn, 12,6 GB | **0,93 sn, 10,4 GB** (2,9×; 4,28 örnek/sn) |
| U-Net | 16 | bellek yetmedi | bellek yetmedi |
| U-Net | 8 | bellek yetmedi | 1,44 sn, 10,8 GB (5,55 örnek/sn) |
| U-Net | 4 | 1,71 sn, 11,8 GB | 0,72 sn, 5,8 GB (2,4×; 5,52 örnek/sn) |

- Bütün ölçümlerde kayıp sonlu kaldı ve 20 adımda düştü.
- BRIGHT'ın batch 16'sı tek T4'e sığmıyor. Seçenekler F3'te: batch 4 ya da 4 adımlık gradyan biriktirmeyle etkin batch 16. Biriktirmede örnek başına süre aynı kalır.

## 6. Checkpoint ve kaldığı yerden devam
- **Tam checkpoint** (DamageFormer: model, AdamW, AMP ölçekleyicisi, rastgelelik durumları): 793 MB. Kaydetme 0,76 sn, yükleme 0,61 sn.
- **Devam testi:** Ayrı bir Kaggle çalıştırmasında, pilotun çıktısındaki checkpoint'ten devam edildi. AdamW adım sayaçları 10'a geri yüklendi, 5 ek adımdan sonra 15'e çıktı. Kayıplar sonlu kaldı (0,13–0,44).
- Rastgelelik durumlarının (torch, numpy) birebir geri geldiği yerel birim testinde doğrulanıyor (`tests/test_torch_parts.py`).

## 7. İki GPU ve kota
- **Aynı anda iki koşu:** Her T4'te bir DamageFormer eğitimi (batch 4, fp16) çalıştırıldı.
  - Tek başına, GPU 1'de: 4,99 örnek/sn.
  - Birlikte: 4,21 (GPU 0) + 4,87 (GPU 1) örnek/sn.
  - Toplam iş hızı **1,82×**.
  - GPU 0, notebook'un CUDA bağlamını da taşıdığı için biraz yavaş.
- **Kota:** Pilotun iki çalıştırmasından önce kota 00:00 / 30 saatti, sonra 00:36. İki çalıştırma toplam yaklaşık 37 dakika sürdü (7,5 dakikalık iptal edilen ilk çalıştırma ve 29,5 dakikalık ikincisi). T4×2, kotadan duvar saatiyle **1×** düşüyor. 2022 tarihli Kaggle personel mesajı doğrulandı.
- **Sonuç:** Haftalık 30 saat kotayla, iki koşu yan yana çalışınca tek T4 eşdeğeri yaklaşık 55 saatlik iş yapılabilir (30 × 1,82).

## 8. F3 için girdiler
Kararlar F3'te verilir; F2 bunlar için şu sayıları sağlıyor:
- **Hassasiyet:** fp16 eğitimi 2,4–2,9 kat, tahmini 2,5–2,6 kat hızlandırıyor. Bina etiketleri fp32 ile %99,95 ve üzerinde aynı.
- **Batch:** DamageFormer'da crop 640 ile en fazla 4.
- **Paralellik:** Kollar ya da tohumlar ikişer ikişer aynı anda koşturulabilir.
- **RQ2 maliyeti (kaba tahmin, veri okuma hariç):**
  - BRIGHT'ın tam eğitimi 50.000 iterasyon × batch 16 = 800.000 örnek.
  - Tek T4'te fp16 ile bu, DamageFormer'da yaklaşık 52 saat (800.000 / 4,28 örnek/sn), U-Net'te yaklaşık 40 saat (batch 8).
  - 9 tam eğitim yaklaşık 360–470 T4 saati eder. Bu, iki koşu yan yana çalışsa bile yaklaşık 6,5–8,5 haftalık kotanın tamamı demek.
  - ROADMAP Bölüm 7'deki üç seçenekten biri F3'te bu sayıyla seçilir.
- **Soğuk başlangıç:** Bölüm 3'teki bulgu.

## 9. Notlar
- BRIGHT'ın `lovasz_loss.py` dosyası Python 3.13'te `SyntaxWarning` veriyor (kaçış dizileri, `is 'present'`). Zararsız; sabit commit'teki koda dokunulmuyor.
- Pilot iki kez çalıştırıldı. İlk çalıştırma, günlük sayfası canlı güncellenmediği için yanlışlıkla takılmış sanılıp iptal edildi. Sonuçlar ikinci çalıştırmadan.
