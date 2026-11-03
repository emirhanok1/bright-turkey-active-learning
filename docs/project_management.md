# Proje yönetimi (F4)

2209-A formunun 3. bölümünün (çalışma takvimi, risk yönetimi, araştırma olanakları), bütçenin ve 4. bölümün (yaygın etki) içeriği. Form metinleri F5'te bu belgeden yazılır. Formda marka adları öne çıkarılmaz (ÇD 4.1.8); burada geçen platform adları formda genel adlarıyla yazılır.

Kaynaklar: 2209-A Çağrı Duyurusu (ÇD) ve Başvuru İçeriği Bilgi Notu (BN), 2026 çağrısı; `basvuru/` klasöründeki PDF'lerden okundu (3 Kasım).

## 0. Kararlar (3 Kasım, Emirhan)
1. **Takvim çerçevesi:** Proje süresi sonuçların ilanından itibaren en fazla 12 ay (ÇD 6.1); ilan muhtemelen Mayıs 2027. Çalışmalar ise bitirme projesi olarak Kasım 2026'da başladı. Karar:
   - Formdaki çalışma takvimi bütün araştırmayı göreli aylarla (Ay 1–12) kapsar.
   - Formun 5. bölümüne açıkça yazılır: proje aynı zamanda yürütücünün bitirme projesidir ve çalışmalar Kasım 2026'da başlamıştır.
   - Başvurudaki ön çalışma F1–F2 sonuçlarıdır (Bölüm 1.3).
   - Bütçe kalemleri ilandan sonraki dönemde harcanacak işlere bağlanır.
2. **Bütçe yaklaşımı:** Küçük ve gerçek ihtiyaca dayalı (Bölüm 4). Ücretsiz GPU kotası bütün planı karşılıyor; bütçe bu kotaya bağımlılığın riskini ve veri yedeğini karşılar.
   - Bir tanıdığın Colab giderinin 2209-A'da ödendiği bilgisi var (ikincil bilgi). Fatura yürütücü adına olmalı (ÇD 6.2). Hangi belgenin sunulduğu o kişiye sorulacak.

## 1. Çalışma takvimi

### 1.1 Kurallar (BN 3.1)
- Toplam süre en fazla 12 ay. İş paketlerinin toplam süresi proje süresinden uzun olamaz. İş paketleri örtüşmeyecek biçimde kuruldu; toplamları tam 12 ay, böylece kural hangi anlamda okunursa okunsun sağlanıyor.
- Literatür taraması, sonuç raporu, sonuçların paylaşımı ve malzeme alımı ayrı iş paketi olamaz. Bunlar iş paketlerinin içinde sürer.
- Başarı ölçütü ölçülebilir olmalı. "Başarıya katkı" sütununun toplamı 100.
- Başarı ölçütleri sonucun yönüne bağlı değildir: hipotezin desteklenmemesi de ölçütü karşılar (ROADMAP Bölüm 1, "sonuç dili").

### 1.2 İş paketleri
Hepsini yürütücü gerçekleştirir.

| No | Ad ve hedef | Ay | Başarı ölçütü | Katkı (%) |
|---|---|---|---|---|
| İP1 | **Deney altyapısı.** Eğitim maskesi üretimi, bina düzeyi ölçüm ve istatistik modülleri, yapılandırma ve tohum yönetimi, koşu kaydı ve kaldığı yerden devam. | 1–2 | (1) Eğitim → tahmin → bina düzeyi ölçüm → kayıt zinciri tek komutla çalışır. (2) Ölçüm ve istatistik modülleri elle hesaplanmış örnekte aynı sonucu verir (otomatik testler). (3) Kesilen bir koşu aynı kimlikle kaldığı adımdan devam eder. | 15 |
| İP2 | **Başlangıç çizgileri ve ayarların vekil hedefte seçimi.** Alt sınır: sıfır örnekli model. Üst sınır: aday havuzunun tamamıyla ince ayar. Eğitim miktarı, kaynak karışımı, arka plan maskesi ve bina düzeyine aktarım yöntemi Noto depreminde (vekil hedef) seçilir. | 3 | (1) Alt ve üst sınır test bölgesinde bina düzeyinde raporlanır (üst sınır 3 tohum). (2) Dört ayar, Türkiye test etiketleri hiç kullanılmadan seçilip protokole yazılır ve dondurulur. (3) Vekil hedefte her bütçede ince ayarlı modelin sıfır örnekli modele göre durumu raporlanır. | 15 |
| İP3 | **Aktif öğrenme ana deneyi (RQ1).** Rastgele, entropi ve k-center seçimi; %1 başlangıçtan %5'e dört sorgu turu; 3 tohum. Süre ve kota elverdikçe sırayla: tohum 4–5, hibrit kol (tetik koşulunda), %7,5–%20 bütçeleri, "her turda sıfırdan eğitim" duyarlılık testi. | 4–7 | (1) 3 tohumda 39 eğitimin hepsi aynı koşullarda tamamlanır ve kaydedilir: tohum başına 1 ortak başlangıç + 3 strateji × 4 tur. (2) H1, Bonferroni düzeltmeli %97,5 blok bootstrap güven aralığı ve tohum tutarlılığı kuralıyla, etki büyüklüğüyle birlikte "desteklendi" ya da "desteklenmedi" diye raporlanır. | 40 |
| İP4 | **İkincil analizler.** RQ3: optik görüntü yokken başarı ve modalite düşürme (4 koşul). RQ2 (keşif, ek analiz): yalnız deprem, deprem dışı ve bütün olaylardan oluşan, bina sayısı eşitlenmiş kaynak havuzları. | 8–10 | (1) RQ3'ün dört koşulu aday havuzunun tamamıyla 3 tohumda raporlanır; H3 −3 puan payı ve tohum tutarlılığı kuralıyla değerlendirilir. (2) Üç kaynak havuzu 1 tohumla eğitilir; Türkiye'deki sonuçlar havuz özellikleri tablosuyla, karar kuralı uygulanmadan raporlanır. | 20 |
| İP5 | **Hasar haritası prototipi.** Test bölgesindeki bina tahminlerinin coğrafi veri olarak dışa aktarılması ve tek sayfalık web haritası. | 11–12 | (1) Test bölgesindeki 26.326 binanın gerçek sınıfı, tahmini ve belirsizliği coğrafi veri dosyasına aktarılır. (2) Harita herkese açık bir adreste yayımlanır; veri lisans atıfları eksiksizdir. | 10 |

Toplam katkı 100. Asgari plan (ROADMAP Bölüm 2): İP1, İP2, İP3'ün ilk ölçütü ve İP5. İP3'ün genişletmeleri ve İP4, kota ve süre yetmezse ROADMAP Bölüm 2'deki sıranın sonundan kesilir (Bölüm 2, R5).

### 1.3 İş paketi ↔ yürütme fazı ↔ GPU
Kota saatleri `scripts/estimate_gpu_hours.py` çıktısından (E = 10, %30 pay, iki GPU yan yana). Kapasite haftalık 30 saatlik kotadan hesaplandı.

| İP | ROADMAP fazı | F3 satırları | Kota saati | Dönemin kota kapasitesi | Kullanım |
|---|---|---|---|---|---|
| İP1 | P0 | — | ≈ 0 (yerel geliştirme, kısa Kaggle testleri) | — | — |
| İP2 | P1 | P1'in beş satırı | 31,5 | 1 ay ≈ 130 | %24 |
| İP3 | P3 | Çekirdek + G1, G2, G4, G6 | 35,8 + 107,4 = 143,2 | 4 ay ≈ 520 | %28 |
| İP4 | P4 + P2 | G3, G7 + G5 | 74,0 | 3 ay ≈ 390 | %19 |
| İP5 | P5 | — | ≈ 0 (kaydedilmiş tahminlerden) | — | — |

Toplam 248,7 kota saati; F3 tablosuyla aynı. Asgari plan (İP2 + İP3 çekirdeği) 67,3 kota saati.

**Başvuruda ön çalışma olarak sunulacaklar (formun 2. bölümü):**
- **F1:** Türkiye etiketleri sayıldı; coğrafi bloklu bölme kuruldu. Test bölgesinde 26.326 bina, 450 yıkılmış bina, yıkılmış içeren 23 blok, 7 yerleşim var (`data_summary.md`).
- **F2:** BRIGHT makalesinin sıfır örnekli sonuçları birebir yeniden üretildi (DamageFormer 37,20, U-Net 37,82 mIoU). Bizim test bölgemizde sıfır örnekli modelin yıkılmış bina recall'ı 3/450. Eğitim hızı, bellek ve kota ölçüldü (`compute_pilot.md`).

## 2. Risk yönetimi (BN 3.2)
Kural: B planı temel hedeften sapmaya yol açmamalı; yöntem değişikliği varsa ayrıntılandırılır.

| No | İP | Risk | Olasılık | B planı |
|---|---|---|---|---|
| R1 | İP3 | Aktif öğrenme stratejileri rastgele seçimi geçemez. xBD'de belirsizlik tabanlı yöntemler rastgeleyi geçemedi (Dankers 2023). | Orta–yüksek | Temel hedef karşılaştırmanın kendisidir, olumlu sonuç değil. Eşit koşullu karşılaştırma etki büyüklüğü ve güven aralığıyla yine raporlanır. Yöntem değişmez. |
| R2 | İP3 | Soğuk başlangıç: başlangıç kümesinde yıkılmış bina çok az olur ya da entropi kolu yıkılmış binaları bulamaz. F2'de sıfır örnekli model yıkılmış binaların yalnız 3/450'sini yıkılmış olarak buldu. | Orta | Önceden tanımlı tetiklerle (`EXPERIMENT_PROTOCOL.md` Bölüm 6) hibrit kol eklenir: sorgunun yarısı entropi, yarısı rastgele. **Yöntem değişikliği:** Var olan kollar değişmez, yeni bir kol eklenir ve ayrı raporlanır. Başlangıçtaki yıkılmış sayısı her tohum için raporlanır. |
| R3 | İP2, İP3 | Az etiketle ince ayarda model kaynak bilgisini kaybeder ve sıfır örnekli modelden kötüleşir. | Orta | Kaynak olay karolarıyla karışık ince ayar ve eğitim miktarı kuralı İP2'de vekil hedefte seçilir. Yine kötüleşirse bütün kollar aynı kuralı paylaştığı için karşılaştırma geçerli kalır; durum raporlanır. |
| R4 | İP2–İP4 | Ücretsiz bulut GPU kotası azalır ya da ortam erişilemez olur. | Düşük–orta | Bütçedeki bulut GPU aboneliği kullanılır. Batch ve kırpma ayarlarının bellek ve hız etkisi F2'de ölçüldü. Kota yine yetmezse genişletmeler sondan kesilir; asgari plan 67 kota saati tutuyor. |
| R5 | İP3, İP4 | Süre ya da iş yükü tahmini düşük kalır. | Orta | Tahminlerde %30 pay var. Genişletmeler ROADMAP Bölüm 2'deki sıranın sonundan kesilir; asgari plan korunur. |
| R6 | İP4 | Yalnız deprem kaynak havuzu ince: Türkiye dışında 807 yıkılmış bina var (F1). | Yüksek | RQ2 baştan keşif amaçlıdır. Sonuç, havuz özellikleri tablosu ve açık sınırlılıkla "bu havuzlarla gözlenen fark" olarak sunulur. |
| R7 | Tümü | Çok yakın bir çalışma yayımlanır. Sıralı hasar sınıfları için aktif öğrenme yöntemi U2AL (Bonn) yayın sürecinde. | Düşük–orta | Literatür 10 Kasım'dan önce ve proje boyunca taranır. Fark açıkça yazılır: optik + SAR, deprem hedefi, coğrafi bloklu test, bina birimli bütçe. Yöntem aynı veride yayımlanırsa karşılaştırmaya eklenir. |
| R8 | İP1 | Veri ya da hazır model kaynağına erişim kesilir. | Düşük | Sağlama toplamları doğrulanmış özel bir bulut kopyası (F2) ve harici diskte yerel yedek tutulur. Lisans gereği veri yeniden dağıtılmaz. |

**ROADMAP Bölüm 11'den çıkarılanlar:**
- **Testte yıkılmış bina veya bağımsız blok az:** F1'de giderildi (450 yıkılmış, 23 blok).
- **Hazır model yüklenmez:** F2'de giderildi (sonuçlar birebir yeniden üretildi).
- **Coğrafi sızıntı:** Tasarımla önleniyor (100 m tampon, manifest kontrolü; P0 testi).
- **Lisans:** Risk değil, ROADMAP Bölüm 8'deki kural.

## 3. Araştırma olanakları (BN 3.3)
| Olanak | Projede kullanımı |
|---|---|
| Kişisel bilgisayar (GTX 1050, 3 GB) | Kod geliştirme, otomatik testler, sonuç analizi, harita. Eğitim için belleği yetmiyor. |
| Ücretsiz bulut GPU ortamı: 2 × T4 (16 GB), haftalık 30 saat, oturum başına 12 saat | Bütün eğitim ve tahmin. Hız, bellek ve kota F2'de ölçüldü. |
| Açık veri: BRIGHT v2.4 (Zenodo) ve yayımlanmış model ağırlıkları (Zenodo 15349462) | Veri ve başlangıç modeli. Lisans: optik ve etiketler CC BY-NC 4.0, SAR CC BY 4.0. |
| Açık kaynak derin öğrenme ve coğrafi veri kütüphaneleri | Bütün yazılım. |
| Kurum olanakları | **Emirhan'dan bilgi bekleniyor:** Bölümde kullanılabilecek bir GPU sunucusu ya da laboratuvar var mı? Yoksa bu satır çıkarılır. |

## 4. Bütçe
**Kurallar:**
- Üst sınır 12.000 TL. İzin verilen kalemler: makine-teçhizat, sarf malzeme, seyahat, hizmet alımı (ÇD 2.1.1).
- Konferans, yayın ve patent giderleri yazılamaz (ÇD 2.1.2).
- Talep edilen bütçe başvuru kapandıktan sonra değiştirilemez (ÇD 2.2).
- Faturalar yürütücü adına kesilir. Demirbaş, proje bitince üniversite envanterine kaydedilir (ÇD 6.2, 6.8). Kullanılmayan tutar iade edilir.

**Fiyatlar 3 Kasım 2026'da görüldü:**
- Colab fiyat sayfası (Türkiye'de TL gösteriyor).
- akakce.com'da en popüler 1 TB harici HDD'lerin en düşük fiyatları.

Harcama en erken 2027 ortasında yapılacağı ve bütçe sonradan artırılamayacağı için fiyat payı eklendi.

| Tür | Kalem | Hesap | Talep (TL) |
|---|---|---|---|
| Hizmet alımı | Bulut GPU aboneliği: aylık 600 işlem birimi, arka planda çalışma; 4 ay | 4 × 826,80 = 3.307,20; %20 fiyat payıyla 3.968,64 | 4.000 |
| Makine-teçhizat | 1 TB taşınabilir harici disk (HDD) | 3.761,01–4.149,00; %10 fiyat payıyla en fazla 4.563,90 | 4.500 |
| **Toplam** | | | **8.500** |

**Gerekçeler:**
- **Bulut GPU (İP3 süresi, 4 ay):** Ana hipotez İP3'te sınanır. Abonelik iki işe yarar:
  - Ücretsiz kota azalırsa ya da ortam erişilemez olursa İP3'ün sürmesini sağlar (R4).
  - Daha hızlı GPU ve tarayıcı kapalıyken arka planda çalışma, uzun eğitimleri gözetimsiz yürütmeye izin verir. En uzun tek eğitim yaklaşık 5,5 saat.
  - Kullanılmayan tutar iade edilir.
- **Harici disk:**
  - Veri (≈ 7,3 GB), seçilmiş model ağırlıkları ve deney kayıtları bulut dışında yedeklenir (R8).
  - Bulut ortamında oturum çıktısı 20 GB ile sınırlı.
  - Hız gerekmediği için SSD yerine HDD seçildi. 1 TB SSD bugün 6.600–7.600 TL.
  - Proje bitince üniversite envanterine geçer.
- **Yazılmayanlar:**
  - Bilgisayar ya da ekran kartı: tavanı aşıyor, bulut kotası yetiyor.
  - Veri: açık.
  - Harita yayını: ücretsiz barındırma.
  - Seyahat: saha çalışması yok.

## 5. Yaygın etki (formun 4. bölümü)
Çıktılarda TÜBİTAK desteği belirtilir ve çıktılar BİDEB sistemine yüklenir (ÇD 6.6).

| Tür | Beklenen çıktı | Ölçülebilir hedef |
|---|---|---|
| Bilimsel / akademik | Ulusal hakemli konferans bildirisi | 1 bildiri gönderimi (hedef UBMK ya da ASYU 2027) |
| Bilimsel / akademik | Açık kod, bölme manifesti ve deney kayıtları: aynı protokolle başka olaylarda tekrar edilebilirlik | 1 açık depo. Ham veri lisans gereği dahil değil. |
| Ekonomik / ticari / sosyal | Test bölgesi için açık web hasar haritası prototipi: bina başına tahmin ve belirsizlik | 1 prototip, herkese açık |
| Ekonomik / ticari / sosyal | Afet sonrası sınırlı etiketleme emeğinin hangi binalara harcanacağına dair ölçülmüş kanıt: etiket bütçesi – yıkılmış recall eğrisi | Bildiri ve açık depoda raporlanır |
| Yeni proje | **Emirhan ve danışmanın kararı:** Yöntemi BRIGHT'taki diğer olaylara ve sahadan toplanan etiketlere genişleten bir proje önerisi (ör. lisansüstü tez önerisi ya da danışmanla yeni bir araştırma projesi) | 1 öneri |

## 6. Tutarlılık (F6 matrisinin taslağı)
| Soru | İP | Başarı ölçütü | Risk | Yaygın etki |
|---|---|---|---|---|
| RQ1 / H1 | İP3 (İP1–İP2 önkoşul) | İP3 (1), (2) | R1, R2, R3, R5 | Bildiri, eğri, açık depo |
| RQ3 / H3 | İP4 | İP4 (1) | R4, R5 | Bildiri (koşullu ikinci bildiri) |
| RQ2 / H2 (keşif) | İP4 | İP4 (2) | R6 | Açık depo |
| Uygulama | İP5 | İP5 (1), (2) | R4 | Harita prototipi |
