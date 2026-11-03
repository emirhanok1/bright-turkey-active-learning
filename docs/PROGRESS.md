# İlerleme

| Faz | Durum | Tarih | Not |
|---|---|---|---|
| F0 Hazırlık | Devam ediyor | 27 Eki – 2 Kas | Repo ve yol haritası hazır. Kaggle telefonu doğrulandı (GPU kotası 30 saat/hafta), başvuru belgeleri indirildi. Kalan: ARBİS |
| F1 Veri pilotu | Bitti (onaylandı) | 1 Kas | Sayılar doğrulandı; bölme, manifest ve harita hazır (`data_summary.md`) |
| F2 Hesaplama pilotu | Bitti (onaylandı) | 2–3 Kas | Makale birebir yeniden üretildi; süreler ve kota ölçüldü (`compute_pilot.md`) |
| F3 Deney protokolü | Bitti (onaylandı) | 3 Kas | `EXPERIMENT_PROTOCOL.md`; GPU saatleri `scripts/estimate_gpu_hours.py` |
| F4 Proje yönetimi | Bitti (onaylandı) | 3 Kas | `project_management.md`. Kurumda altyapı yok; yeni proje çıktısı yüksek lisans tez önerisi |
| F5 Form metinleri | Bitti (onaylandı) | 3 Kas | Bütün bölümler ve özet onaylandı; tam taslak `basvuru/2209-A_taslak_tam.docx` (repo dışında) |
| F6 Revizyon ve kalite kontrolü | Devam ediyor | 3 Kas – | Kaynak doğrulama tablosu hazır; hakem okuması düzeltmeleri işlendi. Kalan: U2AL'a 9 Kasım civarında yeniden bakmak, danışman kararı |
| F7 TYBS | Hazırlık bitti | 3 Kas – | Giriş rehberi ve düz metinler `basvuru/` altında; girişi Emirhan yapar. Son gün 11 Kas 17:30 (danışman onayı dahil) |
| F8 E-imza | Bekliyor | 16–23 Kas | |

## Günlük
- **29 Eki 2026:** Repo açıldı. Yol haritası ve kapsam kararı (001) yazıldı.
- **29 Eki 2026:** Dört risk önlemi plana işlendi:
  - RQ2 keşif amaçlı
  - GPU yetmezse kesme sırası
  - yıkılmış oranına göre tabakalı test blokları
  - hibrit kolun tetiği
- **29 Eki 2026:** Plan dış gözden geçirmeye göre yeniden yazıldı (karar 002):
  - RQ1 tek birincil hedef
  - asgari plan ve sıralı genişletmeler
  - Türkiye'de doğrulama seti yok
  - eğitim maskesi kuralı
  - istatistik ve yeterlilik ölçütleri
  - RQ2/RQ3 koşul tabloları
  - tam koşu matrisi şartı
- **29 Eki 2026:** Gözden geçirme düzeltmeleri (karar 003):
  - istatistik karar kuralı düzeltildi
  - kaynak karışık ince ayar seçeneği eklendi
  - Noto vekil hedef olarak belirlendi
  - RQ2 başvuruda ek analiz oldu
  - ana bildiri hedefi UBMK/ASYU oldu
  - Zenodo modelleri ve SİU tarihleri doğrulandı
- **29 Eki 2026:** Teknik başlangıç ve yenilik araştırması kaynağından doğrulandı (karar 004):
  - Noto etiketleri açık, vekil hedef kullanılabilir
  - instance etiketlerinin Zenodo kaydı bulundu
  - Kaggle sınırları resmî dokümandan alındı
  - P0'a koşu kaydı ve kaldığı yerden devam kuralları eklendi
  - aktif öğrenme riski yükseltildi, yakın çalışma riski eklendi
- **30 Eki 2026:** Danışmanın notları:
  - başvuru formu TÜBİTAK sayfasından indirilip doldurulacak
  - taslak son güne bırakılmayacak; danışman okuyup revizyon verecek
  - kaynakçada uydurma kaynağa sıfır tolerans
- **1 Kas 2026:** Takvim sıkıştırıldı. Form iki parça halinde danışmana gidecek: 3 Kasım ve 5 Kasım.
- **1 Kas 2026:** F1 veri pilotu (`data_summary.md`):
  - Türkiye sayıları doğrulandı: 1.001 karo, 119.714 bina. Eksik 113 karo, 2026 yarışmasının holdout listesi.
  - Sınıf kodları sabitlendi: 0 arka plan, 1 hasarsız, 2 hasarlı, 3 yıkılmış.
  - Bina birimi, çakışma ve küçük bina kuralları yazıldı.
  - Bölme kuruldu: 3×3 karoluk bloklar, 100 m tampon, N_P = 84.668. Testte 450 yıkılmış, yıkılmış içeren 23 blok, 7 yerleşim.
- **2 Kas 2026:** Klasör, dosya, betik ve CSV sütun adları İngilizceye çevrildi; belgeler ve commit mesajları Türkçe kalıyor. Manifestin sütun adları İngilizce oldu; karo ataması değişmedi (değer değer doğrulandı), SHA-256 özeti değişti.
- **2 Kas 2026:** Kaggle P100'ü 15 Eylül 2026'da emekliye ayırmış; hesaplama planları yalnız T4×2'ye göre.
- **2 Kas 2026:** F2 veri hazırlama (Kaggle, CPU, 418 sn):
  - Türkiye 1.114 + Noto 79 karo; instance etiketi 1.001 + 70. Görüntüler HF aynasından çekildi; her dosyanın boyutu ve CRC32'si Zenodo v2.4 ile aynı. Etiket zip'leri ve dört checkpoint MD5 ile doğrulandı.
  - Özel Kaggle veri seti `bright-v24-turkey-noto` (7,31 GB) oluşturuldu. Veri seti, notebook'un kendi içinde çalışan ilk sürümüyle üretildi (commit `91eca1c`); kod sonra `src/bright_al/dataset.py`'ye taşındı.
  - `GITHUB_TOKEN` Secret'ı kayıtlı (Save & Run All) çalıştırmada okunabildi.
- **2 Kas 2026:** F2 pilotu (Kaggle, T4×2, 29,5 dk; ayrıntılar `compute_pilot.md`):
  - Zero-shot mIoU makaleyle aynı: DamageFormer 37,20, U-Net 37,82.
  - Bizim test bölmemizde yıkılmış bina recall'ı DamageFormer'da 3/450, U-Net'te 2/450.
  - DamageFormer crop 640'ta en fazla batch 4 alıyor. fp16 eğitimi 2,9 kat hızlandırıyor. İki GPU'da yan yana iki koşu toplam 1,82 kat iş hızı veriyor.
  - T4×2 kotadan duvar saatiyle 1× düşüyor (kota sayfasında ölçüldü).
- **3 Kas 2026:** Kaldığı yerden devam testi ayrı bir Kaggle çalıştırmasında geçti.
- **3 Kas 2026:** F2 doğrulandı ve onaylandı:
  - `compute_pilot.md`'deki bütün sayılar Kaggle'daki `f2_results.json` ile betikle karşılaştırıldı. Bir yuvarlama hatası düzeltildi.
  - Devam testindeki düzeltme, uyarıları hataya çeviren yerel testle ve negatif kontrolle doğrulandı.
- **3 Kas 2026:** F3 deney protokolü yazıldı (`EXPERIMENT_PROTOCOL.md`):
  - Eğitim ayarları sabitlendi: batch 4, fp16, sabit öğrenme oranı.
  - Eğitim miktarı kuralı ve P1 aday kümeleri yazıldı. k-center katmanı belirlendi: `fusion_layer_3`.
  - Hibrit kol tetikleri: başlangıç kümesinde ≤ 5 yıkılmış, ya da entropi kolu ilk iki sorguda rastgeleden az yıkılmış seçerse.
  - p = 0,5. 2 × 2 blok duyarlılık analizi: 27 üst blok.
  - RQ2 küçültüldü.
  - Asgari plan yaklaşık 67 kota saati (2,2 hafta); bütün genişletmelerle 249 saat (8,3 hafta).
- **3 Kas 2026:** F3 onaylandı. Onaydan önceki taramada, 2 Kasım'daki karo okuma düzeltmesinin testi olmadığı görüldü; test eklendi (eski kodla düşüyor). F4 başladı.
- **3 Kas 2026:** F4 proje yönetimi yazıldı (`project_management.md`):
  - Takvim kararı: Formda bütün araştırma göreli aylarla (Ay 1–12) yazılır.
  - Beş iş paketi örtüşmeden 12 ayı dolduruyor; katkılar 15/15/40/20/10. En yoğun dönemde haftalık kotanın en fazla %28'i kullanılıyor.
  - Risk tablosu güncellendi (8 risk). F1–F2'de giderilen riskler çıkarıldı.
  - Bütçe 8.500 TL: bulut GPU aboneliği 4 ay (4.000 TL) ve 1 TB harici disk (4.500 TL). Fiyatlar 3 Kasım'da kaynağından görüldü; harcama 2027'de olacağı için fiyat payı eklendi.
  - Bütün sayılar GPU betiğiyle ve aritmetikle otomatik olarak karşılaştırıldı.
- **3 Kas 2026:** Emirhan'ın düzeltmeleri: formda bitirme projesi notu olmayacak; risk tablosundaki iş paketi sütunu ve tutarlılık tablosu kaldırıldı. Aralık sonu hedefi ROADMAP Bölüm 10'a eklendi: P0 ve P1 biter, tek tohumla uçtan uca ilk eğri ve ilk statik harita.
- **3 Kas 2026:** F4 onaylandı. F5 başladı:
  - Kaynak açıkları kapandı. Russo yayımlanmış sürümden, Moya ve Wang tam metinden doğrulandı. Ploton ve Russo alıntıları metinde eşleşti. Bütün DOI'ler Crossref ve DataCite'tan yeniden sorgulandı.
  - Düzeltme: 1 Kasım'da yalnız özete dayanarak "Wang 2022 Sendai çalışması değil" denmişti. Tam metin çalışmanın Sendai'de yapıldığını gösterdi; ilk bilgi doğruymuş.
  - Doğrulanmış kaynak tablosu bulgular dosyasının 5d bölümünde. 1.1 ve kaynakça taslağı yazıldı; sayılar ve künyeler betikle denetlendi.
- **3 Kas 2026:** F5 bölümleri yazıldı:
  - 2 Yöntem, 3.1–3.3, 4 Yaygın Etki ve bütçe onaylandı.
  - 5. bölüme bölme haritasının Türkçe kopyası eklendi. Harita repodaki koddan yeniden üretildi; bölme, manifestle karo karo aynı.
  - Özet 329 kelime, onay bekliyor.
  - 16 atıf ile 16 kaynak birebir eşleşiyor.
- **3 Kas 2026:** F5 onaylandı. F6 başladı:
  - Kaynakçadaki 12 DOI doi.org'da çözülüyor; 4 bağlantı çalışıyor.
  - Kaynak doğrulama tablosu hazırlandı (16 kaynak). Tablodaki 21 alıntının hepsi tam metinlerde betikle bulundu.
  - U2AL için yayımlanmış bir sürüm bulunamadı; BRIGHT üzerinde aktif öğrenme yapan çalışmaya rastlanmadı.
  - Hakem gözüyle okumadan çıkan beş düzeltme onaylandı ve işlendi:
    - 1.1'e kapsam ve sınırlar paragrafı eklendi.
    - Yöntem'deki "etiketsiz pikseller" yanlışı düzeltildi; doğrusu arka plan pikselleri.
    - 1.2 ve 3.1'de aynı kavram için terim birliği sağlandı.
    - Özette ayar seçiminin yeri netleştirildi.
    - Yöntem'e strateji seçiminin gerekçesi eklendi.
- **3 Kas 2026:** F7 hazırlığı: TYBS giriş rehberi ve TYBS'ye yapıştırılacak düz metinler (`basvuru/tybs_metin/`) hazırlandı. ÜYZ Rehberi 1.2.1–1.2.2 okundu; sabit beyan satırının kod, analiz ve görsel kullanımını kapsamadığı görüldü. Güncel satır önerildi, karar Emirhan'da.
- **3 Kas 2026:** P0 (deney altyapısı) başladı. TYBS işleri Emirhan'da paralel sürüyor.
  - Bina dizini ve eğitim maskesi yazıldı. Çakışma kuralı protokole işlendi; F1'de önerilmiş ama F3'te protokole yazılmamıştı.
  - Gerçek veriyle doğrulandı:
    - Dizin, F1 sayılarıyla birebir aynı: havuz 84.668, test 26.326 bina; 34 test bloğunun 23'ünde yıkılmış var.
    - Bütün binalar açıkken maske, BRIGHT'ın piksel etiketiyle etiketli piksellerde %99,93, arka planda %99,93 aynı.
  - Kasıtlı iki hatayı testler yakaladı (negatif kontrol).
- **3 Kas 2026:** P0 ilerleme:
  - Bina düzeyine aktarım yazıldı: ortalama olasılık, çoğunluk oyu ve sınıf ağırlıklı oy. Bina başına oy ve ortalama entropi özeti ile AULC eklendi.
  - İstatistik modülü yazıldı: eşleştirilmiş blok bootstrap, Bonferroni düzeltmeli H1, −3 puan paylı H3, 2×2 üst bloklar. Gerçek test bölmesinde protokoldeki sayılar çıktı: 34/23 blok, 27/18 üst blok, tek üst blokta en fazla %21,6 yıkılmış.
  - Seçim stratejileri yazıldı: rastgele, entropi, açgözlü k-merkez, hibrit. k-merkez elle hesaplanmış örnekle ve saf bir referans uygulamayla aynı sonucu veriyor. Gerçek boyutta CPU'da 17,7 sn sürüyor.
  - Her adımda kasıtlı hatalar testlere yakalatıldı.
- **3 Kas 2026:** P0 havuz geçişi yazıldı: bina başına ortalama entropi ve k-merkez özelliği. Özellik, ayak izinin 4×4 havuzlamayla ağırlıklı ortalaması, L2 normalize.
  - Yerel Python'a torchvision 0.27.0+cpu kuruldu (Emirhan onayıyla; torch'a dokunulmadı).
  - Gerçek DamageFormer mimarisi yerelde çalıştırıldı: `fusion_layer_3` çıktısı 256 kanal ve 1/4 çözünürlük. F3'ten beri açık olan varsayım doğrulandı. Çalışma sırasında da her karoda kontrol ediliyor.
  - Hücre ağırlıkları PyTorch'un `avg_pool2d` sonucuyla, bina özelliği kaba kuvvet hesabıyla aynı. Kasıtlı hata testlere yakalatıldı.
- **3 Kas 2026:** P0 eğitim döngüsü yazıldı.
  - Etiketli binanın merkezini içeren kırpıntı; kaynak karolarda BRIGHT'ın kırpma kuralı; BRIGHT'ın çevirme ve döndürmesi (kaynaktan doğrulandı: döndürme her zaman, k ∈ {1, 2, 3}).
  - Turun örnek planı baştan üretiliyor.
  - Testler: Artırma, 12 kombinasyonun hepsinde BRIGHT'ın numpy işlemleriyle birebir aynı. Kesilip devam eden tur, kesintisiz turla sıfır toleransla aynı ağırlıkları veriyor.
  - S'nin 4'ün katına yuvarlanması protokole işlendi.
- **3 Kas 2026:** P0 tek komutluk zincir yazıldı: yapılandırma (YAML), koşu kaydı, kaldığı yerden devam ve `python -m bright_al.run`.
  - P1 kararlarının (E, ρ, arka plan, aktarım yöntemi) varsayılanı yok; yapılandırmada açıkça yazılmaları zorunlu.
  - Testler:
    - Sentetik veride üç kol, iki tur uçtan uca çalışıyor.
    - Entropi kolunun 2. turunda ara kayıttan sonra öldürülen koşu, kaldığı batch'ten (3.) devam ediyor; sonuçlar ve son ağırlıklar kesintisiz koşuyla birebir aynı. `experiments.csv`'de yinelenen satır yok.
    - Komut satırı gerçek BRIGHT U-Net'i ve kaybıyla çalıştı.
    - Kasıtlı hatalar yakalandı.
  - Kalan: Kaggle'da gerçek veriyle kısa deneme koşusu; kaynak olaylar ve Noto için veri setinin genişletilmesi.
- **3 Kas 2026:** P0 Kaggle deneme notebook'u hazırlandı (`notebooks/p0_smoke.ipynb`).
  - Ayarlar: %0,5 → %1 bütçe, üç kol, tek tur, E = 1. Tahmini süre yaklaşık 35 dakika.
  - Sonuçlara seçim süresi (`select_seconds`) eklendi.
  - Notebook üreticisinin rastgele hücre kimlikleri sabitlendi; artık her üretimde gereksiz fark çıkmıyor.
- **3 Kas 2026:** P0 Kaggle deneme koşusu başarıyla tamamlandı (Tesla T4, 37 dk, en yüksek GPU belleği 10,1 GB).
  - Gerçek veride bütün zincir uçtan uca çalıştı: tur 0 ile rastgele, entropi ve k-merkez kollarının birer turu. Commit, BRIGHT commit'i ve bölme özeti kayıtlarla tutuyor; bütçeler 423 ve 847, F1 havuzuyla uyumlu.
  - Hata bulundu ve düzeltildi: Makro F1, hiç tahmin edilmeyen sınıfları ortalamadan atıyordu (koşuda 0,976 görünüyordu). F1 artık 2TP/(2TP+FP+FN); bulunamayan sınıf 0 sayılıyor. F2 belgesindeki değerler etkilenmemiş, elle yeniden hesaplandı.
  - Gözlem (bilimsel sonuç değil): %0,5–1 bütçede ve E = 1'de ince ayarlı modeller hiçbir yıkılmış binayı bulamadı (sıfır örnekli model 3/450). Kötüleşme riski (R3) ve soğuk başlangıç (R2) bu ayarda görünüyor; P1'deki E, ρ ve arka plan seçimleri bunun için var.
  - Ölçülen oranlarla GPU tahmini: asgari 75,1, tümü 277,5 kota saati (%30 paylı). F3'teki pay farkı karşılıyor.
- **3 Kas 2026:** Form ve F4 belgesindeki GPU saatleri, P0'da ölçülen oranlara güncellendi (Emirhan onayıyla).
  - Yeni değerler: asgari yaklaşık 75, bütün genişletmeler yaklaşık 280 kota saati (önce 67 ve 249).
  - Yöntem'de kaynağı "deney kodunun ön sürümüyle gerçek veride yapılan deneme koşusu" olarak yazıldı.
  - Tam taslak ve TYBS düz metinleri yeniden üretildi; eski sayı kalmadı.
- **3 Kas 2026:** P0 kaynak olaylar hazırlığı:
  - Kaynaktan kontrol edildi: BRIGHT'ın doğrulama listeleri, 2026 holdout'uyla aynı ve 14 olayın hiçbirinde bina etiketi yok. Bu yüzden aktarım yöntemi kararı Noto'ya taşındı; Noto'yu görmemiş hazır modelle, yalnız tahminle. Protokol ve ROADMAP güncellendi.
  - Formda dört cümle buna göre düzeltildi (1.2, Yöntem, 3.1, Özet): Artık bütün ayarlar Noto'da seçiliyor. Tam taslak ve TYBS metinleri yeniden üretildi.
  - Kaynak karolar `splits/source_tiles.txt`: 9 olay, 1.958 karo, sabit BRIGHT commit'indeki listelerden, SHA-256 ile.
  - Hugging Face ve Zenodo arşivleri 9 olayın 2.202 dosyasında boyut ve CRC32 olarak aynı. Bütün karolar 1024×1024.
  - Kaynak veri seti için Kaggle notebook'u hazırlandı (`p0_sources_prep`, CPU, yaklaşık 7 GB). Kaynak örnekler artık ayrı veri setinden okunuyor.
  - Veri seti bulucu, birden fazla veri seti bağlandığında yanlışlıkla durmayacak şekilde düzeltildi.

