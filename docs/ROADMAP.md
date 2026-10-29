# Yol Haritası

**Proje:** Optik ve SAR Uydu Görüntüleriyle Deprem Sonrası Bina Hasar Tespiti: 2023 Türkiye Depreminde Az Etiketle Uyarlama
**Yürütücü:** Emirhan Oktay (Kocaeli Üniversitesi, Bilişim Sistemleri Mühendisliği)
**Kapsam:** TÜBİTAK 2209-A başvurusu (son gün 11 Kasım 2026, 17:30) ve bitirme projesi.

Bu belge projenin tek plan kaynağıdır. Fazların durumu `ILERLEME.md` dosyasında, kararlar ise `kararlar/` klasöründe tutulur.

---

## 1. Araştırma soruları ve hipotezler

**Ana soru (RQ1)**
Türkiye 2023 depreminde, coğrafi olarak ayrılmış sabit bir test alanında, aynı bina etiket bütçesiyle belirsizlik ve çeşitlilik tabanlı bina seçimi, rastgele seçime göre yıkılmış bina recall'ını ve sınıf bazlı F1'i artırır mı?

**İkincil sorular**
- **RQ2 (kaynak afet türü, keşif amaçlı):** Türkiye'ye aktarımda ön eğitim havuzunun türü ne kadar etkili? Karşılaştırılan havuzlar yalnız deprem, deprem dışı (sel, kasırga, yangın, patlama vb.) ve tümü. Havuzlar eşit veri büyüklüğünde karşılaştırılır.
  - Bu soru keşif amaçlıdır, çünkü yalnız deprem havuzu ince: Türkiye dışında yaklaşık 807 yıkılmış bina var, bunun 791'i Noto depreminde.
- **RQ3 (optik yokluğu):** Uygun afet öncesi optik görüntü bulunmadığında yalnız SAR ile başarı ne kadar düşer? Eğitimde optiği rastgele düşürmek (modality dropout) bu kaybı azaltır mı?

**Hipotezler**
- **H1:** %5 bina bütçesinde belirsizlik veya çeşitlilik tabanlı seçim, yıkılmış bina recall'ında rastgele seçimden yüksek sonuç verir.
- **H2:** Yalnız deprem kaynaklı havuz, eşit büyüklükteki deprem dışı havuza göre Türkiye'de daha yüksek yıkılmış bina recall'ı verir. Keşif amaçlıdır, güçlü bir iddia olarak sunulmaz.
- **H3:** Modality dropout ile eğitilen model, optik yokken yalnız SAR ile eğitilmiş modele yakın ya da ondan iyi sonuç verir.

Hipotezlerin reddedilmesi de raporlanacak bir bulgudur.

---

## 2. Sabit kararlar

| Konu | Karar | Kaynak/gerekçe |
|---|---|---|
| Veri | BRIGHT (Chen vd., ESSD 2025): afet öncesi VHR optik + afet sonrası VHR SAR, 14 olay | Uzman etiketli, açık |
| Hedef olay | Türkiye 2023 depremi; bina etiketleri 2026 instance sürümünden | Sayılar F1'de kendimiz sayılarak kesinleşecek |
| Görev tanımı | Bina ayak izine koşullu hasar sınıflandırma: piksel tahmini, bina sınırları üzerinden bina düzeyine aktarılır | Hakemin "binayı nasıl buluyorsunuz?" sorusunu kapatır |
| Sınıflar | hasarsız / hasarlı / yıkılmış | BRIGHT şeması |
| Ana ölçüt | Bina düzeyinde yıkılmış recall | Kaçırılan yıkılmış bina en pahalı hata |
| Yan ölçütler | Sınıf bazlı precision, recall, F1; macro-F1; karışıklık matrisi; piksel mIoU (BRIGHT ile kıyas); bütçe eğrisi altındaki alan (AULC) | Nadir sınıf için tek ölçüt yetmez |
| Bölme | Türkiye içi coğrafi bloklar: aday havuzu / doğrulama / sabit test; aralarda tampon | Komşu bina sızıntısını önler |
| Bütçe birimi | 1 bina = 1 etiket. Yüzdenin paydası yalnız aday havuzundaki bina sayısı | Piksel ve karo oranlarıyla karışmaz |
| Başlangıç modeli | BRIGHT'ın Türkiye'yi hiç görmemiş hazır modeli (`ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth`, Zenodo 15349462) | Sıfır örnekli başlangıç çizgisi hazır |
| Model ailesi | DamageFormer (ana), U-Net (kontrol) | BRIGHT'ta en güçlü saf PyTorch modeller arasında |
| Hesaplama | Eğitim Kaggle ve Colab GPU'larında (T4/P100). Yerel bilgisayardaki GTX 1050 (3 GB) yalnız veri betikleri ve küçük kod testleri için | Süre F2'de ölçülecek |
| Yayın | 1. bildiri SİU 2027 (son gün 1 Şubat 2027; P1–P2 sonuçları). 2. bildiri aktif öğrenme sonuçlarıyla UBMK/ASYU 2027 | Konferans ücreti 2209-A bütçesine yazılamaz |

### F3'te kesinleşecek açık kararlar
| Konu | Önerilen | Karar ölçütü |
|---|---|---|
| Bütçe adımları | %1 ortak başlangıç → %2, 3, 4, 5 (her turda +1 puan) → %7,5 → %10 → %15 → %20; toplam 8 sorgu turu | F2'deki GPU süresi |
| Tohum sayısı | %5'e kadar 5 tohum; %10–20 için en az 3 | F2'deki GPU süresi |
| Tur sonrası eğitim | Bir önceki turun ağırlıklarından devam (warm-start), her turda sabit adım sayısı. "Her turda sıfırdan" yalnız %5'te duyarlılık testi | Bütün kollarda eşit güncelleme sayısı |
| Bina belirsizliği | Bina içindeki piksellerin ortalama entropisi (toplam değil) | Büyük binalara alan avantajı vermemek |
| Çeşitlilik | Bina gömmelerinde (embedding) k-center | — |
| Hibrit kol | Belirsizlik + çeşitlilik + etiketli kümede az olan sınıfa ağırlık. Planlı bir kol: soğuk başlangıç gözlenirse devreye girer | Tetik koşulu F3'te sayıyla tanımlanır (ör. başlangıç kümesinde tohum başına yıkılmış bina sayısı) |
| Kesme sırası | GPU süresi yetmezse plan sondan kısaltılır: (1) %5'e kadarki eğri, bütün tohumlar (2) %10–20 noktaları (3) hibrit kol (4) "her turda sıfırdan" duyarlılık testi | F2'deki GPU süresi |
| Bina düzeyine aktarım | Çoğunluk oyu, ortalama olasılık ve sınıf ağırlıklı oy, P1'de doğrulama setinde karşılaştırılıp biri dondurulur | — |
| Kaynak havuzu eşitleme | En küçük havuzun bina sayısına alt örnekleme | — |
| Blok büyüklüğü ve tampon | F1'deki konum dağılımına göre | Testte yeterli yıkılmış bina olması |

---

## 3. Değişmez kalite kuralları

1. **Test blokları donduruldu sayılır.** Sorgu, eşik, checkpoint seçimi, erken durdurma ve kaynak seçimi test etiketlerini asla görmez.
2. **Kollar arasında her şey eşit olmalı:** başlangıç bina kimlikleri, model, kayıp fonksiyonu, veri artırma, optimizer, tur başına güncelleme sayısı, doğrulama kuralı. Kollar yalnız seçim stratejisinde farklılaşır.
3. **Doğrulama etiketleri de bütçeden sayılır.** Etiket bütçesine "bedava" doğrulama seti eklenmez.
4. **Her koşu kayıt altında:** konfigürasyon dosyası, tohum, veri manifestinin hash'i, git commit'i ve sonuçlar `deneyler.csv` dosyasına yazılır.
5. **Sayı birimleri karıştırılmaz.** Bina sayısı, bina pikseli ve karo sayısı ayrı raporlanır.
6. **"İlk kez" denmez.** Katkı, en yakın çalışmalarla farkı belirtilerek dar ve kanıtlanabilir biçimde yazılır.
7. **Ham veri repoya girmez.** Görüntüler ve etiketler `data/` altında durur, git dışıdır. Lisans: optik ve etiketler CC BY-NC 4.0, SAR CC BY 4.0.

---

## 4. Bölüm A: 2209-A başvurusu (27 Ekim – 23 Kasım 2026)

Her fazın "bitti" ölçütleri sağlanmadan sonraki faza geçilmez. Her fazın çıktısını yürütücü onaylar.

### F0 · Hazırlık (27–29 Ekim)
- ARBİS kaydı (yürütücü)
- Kaggle hesabının telefonla doğrulanması (GPU için)
- Danışmana 11 Kasım 17:30 onay tarihinin bildirilmesi
- Repo ve yol haritası

**Bitti:** ARBİS tamam, Kaggle'da GPU açılıyor, repo hazır.

### F1 · Veri pilotu (29–31 Ekim)
1. Türkiye bina etiketlerini (instance sürümü) ve karoların konum bilgisini indir.
2. Karo ve bina bazında sınıf sayımlarını çıkar. Ayrıca kaynak olayların sınıf sayımlarını çıkar (RQ2 havuzları için).
3. Karoları konuma göre bölgelere ayır. Coğrafi blokları ve tamponu tanımla. Blokları yıkılmış oranına göre tabakalı dağıtarak aday havuzu, doğrulama ve test bölmelerini oluştur. Testte birden fazla şehir olsun.
4. Her bölmede sınıf bazında bina sayısını raporla.

**Çıktılar:** `scripts/` altında sayım betiği, `docs/veri_ozeti.md`, blok haritası (PNG), `splits/split_manifest.csv`.

**Bitti:**
- Sayılar betikle yeniden üretilebiliyor.
- Testte güven aralığı için yeterli yıkılmış bina var (hedef: birkaç yüz).
- Yalnız deprem kaynak havuzunun yıkılmış bina sayısı raporlandı. Ön bilgi: Haiti 9, Fas 7, Noto 791; ince bir havuz.

### F2 · Hesaplama pilotu (31 Ekim – 2 Kasım)
1. Kaggle notebook'u: BRIGHT kodu, Türkiye görüntüleri, hazır sıfır örnekli model.
2. Hazır modeli BRIGHT'ın kendi Türkiye testinde çalıştırıp makaleyle karşılaştır (DamageFormer sıfır örnekli mIoU 37,20). Ardından bizim test bloklarımızda bina düzeyinde ölç.
3. Kısa bir ince ayar koşusu (200–500 iterasyon): iterasyon süresi ve en yüksek bellek kullanımı. Kırpma boyutu, batch ve karma hassasiyet ayarları sabitlenir.
4. Tam deney matrisi için GPU saati tahmini.

**Bitti:**
- Yeniden üretim sonucu makaleyle tutarlı. Fark varsa nedeni yazıldı.
- Tahmin, Kaggle kotasına 1,5 kat payla sığıyor. Sığmıyorsa matris küçültüldü.

**B planı:** Hazır model yüklenemezse kısa bir U-Net başlangıç çizgisi eğitilir.

### F3 · Deney protokolü (2–3 Kasım)
Bölüm 2'deki açık kararlar kesinleşir ve `docs/DENEY_PROTOKOLU.md` yazılır:
- değişkenler
- koşu matrisi
- istatistik: test bloklarında blok bootstrap güven aralığı, tohumlar arası eşleştirilmiş fark, stratejiler arasında Holm düzeltmesi
- GPU bütçesi

**Bitti:** Her araştırma sorusu bir deneye ve bir ölçüte bağlı. Koşu matrisi bütçeye sığıyor.

### F4 · Proje yönetimi (3–4 Kasım)
- **İş paketleri:** 1.–12. aylar, her iş paketinin başarı ölçütü ve katkı yüzdesi; yüzdelerin toplamı 100. Literatür, rapor, paylaşım ve malzeme alımı ayrı iş paketi değil.
- **Risk ve B planı tablosu.**
- **Bütçe:** en fazla 12.000 TL, her kalemin gerekçesi. Konferans, yayın, konaklama ve yemek giderleri yazılamaz.
- **Yaygın etki:** bilimsel, ekonomik/sosyal ve yeni proje kategorileri.
- **Araştırma olanakları:** kişisel bilgisayar ve bulut GPU.

**Bitti:** Her başarı ölçütü sayısal ve iş paketi tablosuyla tutarlı.

### F5 · Form metinleri (4–7 Kasım)
**Sıra:** 1.1 Önem ve bilimsel nitelik → 1.2 Amaç ve hedefler → 2 Yöntem → 3.1 Çalışma takvimi → 3.2 Risk → 3.3 Araştırma olanakları → 4 Yaygın etki → bütçe gerekçesi → kaynakça → özet (25–450 kelime) → beyan satırı.

Her bölüm ayrı yazılır ve onaylanmadan sonrakine geçilmez.

**Bitti (her bölüm için):**
- En az 350 karakter.
- Rakamlar F1–F4 ile birebir aynı.
- Her kaynağın DOI'si doğrulanmış.
- Marka ve ürün adları öne çıkarılmamış.
- Sonuç vaadi yok.

### F6 · Kalite kontrolü (8 Kasım)
- **Tutarlılık matrisi:** araştırma sorusu ↔ hedef ↔ yöntem ↔ iş paketi ↔ başarı ölçütü ↔ risk ↔ yaygın etki.
- **Biçim kontrolü:** karakter sayımı, DOI ve linkler.
- **Puan kontrolü:** 35/25/20/20 kriterlerine göre zayıf yerlerin düzeltilmesi.
- **Danışman okuması.**

### F7 · TYBS (9–10 Kasım)
- Metin TYBS'ye girilir. Görseller jpg/png olarak yüklenir.
- "Önizle" PDF'i kontrol edilir.
- Gönderim en geç 10 Kasım. Danışman 11 Kasım 17:30'a kadar onaylar.

### F8 · Kurum e-imzası (16–23 Kasım)
Takip edilir.

---

## 5. Bölüm B: Proje yürütme (Kasım 2026 – 2027)

2209-A proje süresi sonuçların ilanından itibaren 12 aydır; ilan muhtemelen Mayıs 2027'de. Bitirme kapsamındaki çalışma Kasım 2026'da başlar. Aşağıdaki fazlar iş paketlerine karşılık gelir.

### P0 · Altyapı (Kasım – Aralık 2026) → İP1
- Veri indirme ve manifest betikleri. Türkiye ve kaynak olaylar için veri yükleyici.
- Bina düzeyi ölçüt modülü (recall, F1, karışıklık matrisi, AULC, blok bootstrap). Küçük bir oyuncak örnekte elle doğrulanır.
- Konfigürasyon sistemi (YAML), tohum yönetimi, `deneyler.csv` günlüğü.

**Bitti:** Uçtan uca bir koşu (eğitim → tahmin → bina ölçütü) tek komutla çalışıyor. Ölçüt modülü oyuncak örnekte doğru.

### P1 · Başlangıç çizgileri (Aralık 2026) → İP1
- Hazır sıfır örnekli modelin bizim bölmemizdeki sonuçları.
- Aday havuzunun tamamıyla ince ayar: tam etiket üst sınırı.
- Bina düzeyine aktarım yöntemlerinin karşılaştırılması (çoğunluk oyu / ortalama olasılık / sınıf ağırlıklı oy). Seçim doğrulama setinde yapılır, sonra dondurulur.

**Bitti:** Alt sınır (sıfır örnekli) ve üst sınır (tam etiket) belli. Aktarım yöntemi donduruldu.

### P2 · Kaynak afet türü (Aralık 2026 – Ocak 2027) → İP2
- Üç havuz eşit bina sayısında: yalnız deprem / deprem dışı / tümü. Ayrıca "tümü, tam boyut" referans kolu.
- Her havuz için Türkiye'de sıfır örnekli test ve %5 rastgele etiketle ince ayar. 3 tohum.

**Bitti:** Havuz farkları güven aralıklarıyla raporlandı. Sonuçlar SİU 2027 bildirisine yetişti (1 Şubat).

**Risk:** Yalnız deprem havuzu ince. Sınırlılık açıkça yazılır.

### P3 · Aktif öğrenme, ana deney (Ocak – Nisan 2027) → İP3
- Kollar: rastgele (coğrafi tabakalı), ortalama entropi, k-center. Hibrit kol, soğuk başlangıç gözlenirse devreye girer (tetik F3'te).
- %1 ortak başlangıçtan bütçe adımlarıyla %20'ye kadar. Warm-start, sabit adım sayısı. Tohum sayısı F3 kararına göre.
- %5'te "her turda sıfırdan" duyarlılık testi.
- Analiz: öğrenme eğrileri, AULC, %5 noktasında eşleştirilmiş farklar, güven aralıkları, Holm düzeltmesi.

**Bitti:** Bütün kollar aynı koşullarda tamamlandı. H1 kabul ya da ret edildi ve istatistiksel olarak raporlandı.

### P4 · Optik yokluğu (Nisan – Mayıs 2027) → İP4
Dört koşul, tam havuzda ve %5 bütçede:
- optik + SAR
- yalnız SAR ile eğitim
- modality dropout ile eğitim + yalnız SAR ile test
- füzyon modelinde testte optiği sıfırlama

**Bitti:** H3 raporlandı. Koşullar birbirine karıştırılmadan ayrı tablolarda.

### P5 · Hasar haritası prototipi (Mayıs – Haziran 2027) → İP5
- Test bloklarında tahmin ve gerçek etiket karşılaştırmasını gösteren statik web harita (MapLibre).
- Lisans atfı, ticari olmayan kullanım. Bütün veri seti yeniden yayımlanmaz.

**Bitti:** Harita yayında, açıklama ve atıflar tam.

### P6 · Yazım (sürekli; yoğun dönem Haziran 2027)
- Bitirme raporu.
- Aktif öğrenme bildirisi (UBMK/ASYU 2027).
- 2209-A sonuç raporu (proje süresi içinde).
- Kod ve dokümantasyonun açık hale getirilmesi.

---

## 6. Riskler ve B planları

| Risk | Olasılık | B planı |
|---|---|---|
| Aktif öğrenme rastgeleyi geçemez | Orta | Eşit koşullu karşılaştırma yine de raporlanır. Literatürdeki karışık bulgularla tartışılır; olumsuz sonuç da katkıdır |
| GPU süresi yetmez | Orta | Tohum veya bütçe adımı azaltılır, kırpma/batch küçültülür. Öncelik %5 noktası |
| Testte yıkılmış bina az | Düşük–orta | Blok tasarımı F1'de buna göre yapılır; gerekirse test alanı büyütülür |
| Yalnız deprem havuzu çok ince | Yüksek | RQ2 keşif amaçlı yazılır. Eşit boyut kıyası küçük ölçekte yapılır, sınırlılık açıkça belirtilir |
| Soğuk başlangıç (başlangıç kümesinde çok az yıkılmış bina) | Orta | Hibrit kol devreye girer. Başlangıçtaki yıkılmış bina sayısı her tohum için raporlanır |
| Hazır model yüklenmez veya tutarsız | Düşük | Kısa U-Net başlangıç çizgisi |
| Coğrafi sızıntı | Düşük | Tampon bölge ve manifest kontrolü |
| Lisans kısıtı (NC) | Düşük | Ticari olmayan kullanım, atıf, veri yeniden dağıtılmaz |

---

## 7. Yeniden üretilebilirlik standardı

- **Kod:** Her deney bir git commit'ine bağlı.
- **Konfigürasyon:** Tek YAML dosyası. Komut satırından gizli parametre geçilmez.
- **Veri:** `split_manifest.csv` ve hash'i. BRIGHT sürüm numarası.
- **Rastgelelik:** Model başlangıcı, minibatch sırası ve sorgu için ayrı tohumlar.
- **Günlük:** `deneyler.csv` (tarih, commit, konfigürasyon, tohum, bütçe, ölçütler).
- **Kararlar:** `docs/kararlar/NNN-baslik.md` (kısa: bağlam, karar, gerekçe).
