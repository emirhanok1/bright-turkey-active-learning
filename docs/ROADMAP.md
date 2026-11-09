# Yol Haritası

**Proje:** Optik ve SAR Uydu Görüntüleriyle Deprem Sonrası Bina Hasar Tespiti: 2023 Türkiye Depreminde Az Etiketle Uyarlama
**Yürütücü:** Emirhan Oktay (Kocaeli Üniversitesi, Bilişim Sistemleri Mühendisliği)
**Kapsam:** TÜBİTAK 2209-A başvurusu (son gün 11 Kasım 2026, 17:30) ve bitirme projesi

Bu belge projenin tek plan kaynağıdır. Fazların durumu `PROGRESS.md` dosyasında, kararlar `decisions/` klasöründe tutulur.

---

## 1. Araştırma soruları ve hipotezler

### Tek birincil hedef
**RQ1:** Türkiye 2023 depreminde, coğrafi olarak ayrılmış sabit bir test alanında, aynı sorgu bütçesiyle belirsizlik ve çeşitlilik tabanlı bina seçimi, rastgele seçime göre bina düzeyinde yıkılmış recall'ı artırır mı?

### İkincil ve keşif amaçlı sorular
- **RQ2 (kaynak havuzu):** Ön eğitim havuzu yalnız depremlerden, deprem dışı afetlerden ya da hepsinden oluştuğunda Türkiye'ye aktarım nasıl değişir?
  - Yalnız deprem havuzu ince: Türkiye dışında 807 yıkılmış bina var (F1'de sayıldı): Noto 791, Haiti 9, Fas 7.
  - Bu yüzden sonuç genel bir "afet türü" bulgusu olarak değil, "bu havuzlarla gözlenen fark" olarak sunulur.
- **RQ3 (optik yokluğu):** Uygun afet öncesi optik görüntü yokken yalnız SAR ile ne kadar başarı korunur? Eğitimde optiği rastgele kapatmak (modality dropout) bu kaybı azaltır mı?

### Hipotezler
- **H1:** %5 sorgu bütçesinde belirsizlik veya çeşitlilik tabanlı seçim, yıkılmış recall'da rastgele seçimden yüksek sonuç verir.
- **H2 (keşif):** Eşit büyüklükte yalnız deprem havuzu, deprem dışı havuza göre Türkiye'de daha yüksek yıkılmış recall verir.
- **H3:** Modality dropout ile eğitilen model, optik yokken, her zaman optiksiz ince ayar yapılan modele yakın ya da ondan iyi sonuç verir.

**Sonuç dili:** Hipotezler "kabul" ya da "ret" edilmez. Etki büyüklüğü ve güven aralığıyla "desteklendi" ya da "desteklenmedi" denir (Bölüm 6). Desteklenmeyen bir hipotez de raporlanacak bir bulgudur.

---

## 2. Asgari tamamlanabilir plan ve genişletmeler

### Asgari plan (mutlaka tamamlanacak)
1. Başvuru fazları F0–F8.
2. **P0 Altyapı ve P1 Başlangıç çizgileri:**
   - alt sınır: sıfır örnekli model
   - üst sınır: aday havuzunun tamamıyla ince ayar
3. **P3 çekirdeği (RQ1):**
   - 3 strateji: rastgele, entropi, k-center
   - %1 başlangıç → %2, %3, %4, %5 (4 sorgu turu)
   - 3 tohum
   - analiz
4. P5'in asgari hali: test bölgesinin statik web haritası.
5. Bitirme raporu.

### Genişletmeler (zaman ve GPU kaldıkça, bu sırayla)
1. P3: tohum sayısını 5'e çıkarmak (%5'e kadarki eğri)
2. P3: hibrit kol. Soğuk başlangıç tetiklenirse (Bölüm 4) bu madde 1. sıraya çıkar.
3. P4: RQ3, aday havuzunun tamamıyla
4. P3: %7,5, %10, %15, %20 bütçeleri
5. P2: RQ2 (keşif). Her havuz için tam eğitim gerektirdiğinden en pahalı genişletme. F3'te küçültüldü: DamageFormer, havuz başına 80.000 örnek, önce 1 tohum (`EXPERIMENT_PROTOCOL.md` Bölüm 8).
6. P3: %5'te "her turda sıfırdan eğitim" duyarlılık testi
7. P4: RQ3, %5 bütçede
8. İkinci bildiri

F4'te iş paketleri bu ayrıma göre kurulur. Asgari plan iş paketlerinin çekirdeğidir. Genişletmeler, B planlarında kısaltılabilecek kısımlar olarak yazılır. Öneri: RQ2 başvuruda ayrı bir iş paketi olmaz, yöntem içinde "ek analiz" olarak yazılır.

---

## 3. Sabit kararlar

| Konu | Karar |
|---|---|
| Veri | BRIGHT (Chen vd., ESSD 2025): afet öncesi VHR optik + afet sonrası VHR SAR, 14 olay, uzman etiketli |
| Hedef olay | Türkiye 2023 depremi, 2026 instance sürümü bina etiketleri: 1.001 karo, 119.714 bina (F1'de sayıldı, `data_summary.md`) |
| Görev | Bina ayak izine koşullu hasar sınıflandırma. Piksel tahmini, bina sınırları içinde bina düzeyine aktarılır |
| Sınıflar | hasarsız / hasarlı / yıkılmış (+ piksel düzeyinde arka plan) |
| Birincil ölçüt | %5 sorgu bütçesinde, test bloklarında bina düzeyi yıkılmış recall |
| Yan ölçütler | yıkılmış precision ve F1, sınıf bazlı F1, macro-F1, karışıklık matrisi, piksel mIoU (BRIGHT ile kıyas), AULC |
| Bölme | Türkiye içi coğrafi bloklar: aday havuzu ve test. Aralarında tampon var. Türkiye'de ayrı doğrulama seti yok (Bölüm 4) |
| Başlangıç modeli | `ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth` (Zenodo 15349462, 268,8 MB; varlığı doğrulandı): BRIGHT'ın Türkiye'yi hiç görmemiş modeli. Aynı kayıtta U-Net karşılığı ve Noto için Noto'yu görmemiş modeller de var |
| Model ailesi | DamageFormer (ana), U-Net (kontrol) |
| Eğitim rejimi | Her turda bir önceki turun ağırlıklarından devam (warm-start). Her turda eşit eğitim miktarı. Erken durdurma ve checkpoint seçimi yok; son ağırlıklar kullanılır |
| Hesaplama | Eğitim Kaggle'da, yedek Colab. Kaggle'ın resmî dokümanlarına göre (29 Ekim'de doğrulandı): oturum en fazla 12 saat, haftalık GPU kotası 30 saat ya da biraz fazlası, 20 GB kalıcı çıktı alanı. GPU: yalnız iki T4; Kaggle P100'ü 15 Eylül 2026'da emekliye ayırdı (2 Kasım'da Kaggle'ın kaggle-api belgesinden ve Google Cloud'un P100 destek sonu duyurusundan doğrulandı). Yerel GTX 1050 (3 GB) yalnız veri betikleri ve küçük kod testleri için |
| Yayın | Zorunlu çıktılar bitirme raporu ve bir bildiri. Hedef bildiri UBMK ya da ASYU 2027 (2027 tarihleri ilan edilmedi; 2026'da son gün haziranda). SİU 2027 yalnız P1 ve erken P3 sonuçları yetişirse: son gün 1 Şubat 2027, en fazla 4 sayfa, Türkçe (doğrulandı). Konferans ücreti 2209-A bütçesine yazılamaz |

### F1–F3'te kesinleşecek açık kararlar
| Konu | Varsayılan | Ne zaman, neye göre |
|---|---|---|
| Sınıf kodları | **Kesinleşti:** 0 arka plan, 1 hasarsız, 2 hasarlı, 3 yıkılmış; instance kodları aynı | F1'de dosyadan okundu. Dönüşüm tablosu protokolde sabitlenir |
| Karo sınırında bölünen bina | **Kesinleşti:** karo başına ayrı örnek (binaların %15,4'ü bölünmüş aday) | F1 (`data_summary.md` Bölüm 4) |
| Tur başına eğitim miktarı | Etiketli bina sayısına bağlı kural (ör. etiketli küme üzerinde sabit sayıda epoch eşdeğeri, üst sınırlı). Aynı bütçede bütün kollar aynı miktarı alır | Seçim yöntemi F3'te yazılır; seçim P1'de vekil hedefte (Noto) yapılır |
| İnce ayar verisi | Türkiye'deki etiketli binalar + sabit oranda kaynak olay karoları. Az etiketle ince ayarda modelin kaynak bilgisini unutmasını önlemek için. Seçenek: yalnız Türkiye | Seçim yöntemi F3'te; seçim P1'de vekil hedefte (Noto) |
| Arka plan pikselleri | Kayba dahil (Bölüm 5) | F3; P1'de "yok say" seçeneğiyle karşılaştırılır |
| Bina düzeyine aktarım | Ortalama olasılık (Bölüm 5). Çoğunluk oyu ve sınıf ağırlıklı oyla karşılaştırılır | P1, Noto'da: önce Noto'yu görmemiş hazır modelle, sonra ızgarada seçilen ayarın tahminleriyle (gerekçe `EXPERIMENT_PROTOCOL.md` Bölüm 4) |
| Kayıpta sınıf ağırlığı | Yok (BRIGHT'ın kaybı). Seçenek: hasar CE'sinde ters karekök sıklık ağırlığı, kaynak karolardan | P0'da eklendi (4 Kasım); P1'de Noto'da seçilir |
| k-center özellikleri | Karar katmanından önceki özellik haritası, ayak izi içinde ortalanır, L2 normalize edilir | F3; katman adı koda bakılarak sabitlenir |
| Hibrit kol tetiği | Bölüm 4 | F3'te sayıyla |
| Tohum sayısı | Asgari 3, genişletmede 5 | F2 süre ölçümü |

**F3 sonucu (3 Kasım):** Bu kararlar ve P1'de seçilecek olanların aday kümeleri `EXPERIMENT_PROTOCOL.md`'de. P1'de seçilen değerler orada dondurulur.

---

## 4. Etiket bütçesi ve maliyet tanımları

| Terim | Tanım |
|---|---|
| **Aday havuzu (P)** | Aday havuzu bloklarındaki bütün bina örnekleri. Sayısı N_P |
| **Sorgu bütçesi** | Aktif öğrenmenin eğitim için etiketini açtığı bina sayısı ÷ N_P. %1'lik başlangıç dahil. "%5" her zaman bu oran demektir |
| **Test (T)** | Test bloklarındaki binalar. Hiçbir karara girmez; yalnız raporlama içindir |
| **Doğrulama** | Türkiye'de ayrı doğrulama seti yok. Tasarım kararları Türkiye dışında verilir:<br>• Aktarım yöntemi: Noto'da, Noto'yu görmemiş hazır modelin tahminleriyle. BRIGHT'ın doğrulama karolarında bina etiketi yok (P0'da kontrol edildi).<br>• Arka plan maskesi: Noto'da, eğitimle (F3).<br>• Eğitim miktarı kuralı ve ince ayar verisi: Noto depremini "vekil hedef" alarak. Noto'yu hiç görmemiş hazır DamageFormer modeli kullanılır (Zenodo'da var, doğrulandı) ve aynı az etiket protokolü uygulanır. Noto etiketleri açık: 79 karo; instance etiketi 70 karoda, toplam 6.981 bina (hasarsız 5.907 / hasarlı 283 / yıkılmış 791). Vekil hedef küçük olduğundan yalnız kaba kararlar için kullanılır.<br>Bu kararlar Türkiye test etiketlerini görmez. |
| **Toplam etiketleme maliyeti** | Türkiye'de açılan etiketlerin toplamı, yani sorgu bütçesinin kendisi. Gizli bir doğrulama maliyeti yoktur. Bu, yeni bir afette gerçekçi olan durumdur |

**Gerçek sayılar (F1):** N_P = 84.668, yani %1 = 847 bina, %5 = 4.233 bina.

**Soğuk başlangıç göstergesi:** Her tohum için %1'lik başlangıç kümesindeki yıkılmış bina sayısı raporlanır. Havuzda yıkılmış oranı %1,51; 847 binada yaklaşık 13 yıkılmış bina beklenir. Hibrit kol iki durumdan birinde tetiklenir; eşikler F3'te sayıyla yazılır:
- Bir tohumda başlangıç kümesindeki yıkılmış sayısı bir eşiğin altında kalırsa
- Entropi kolu ilk iki turda rastgeleden daha az yıkılmış bina seçerse

---

## 5. Bina etiketinden piksel kaybına

### Eğitim maskesi (her tur yeniden üretilir)
| Piksel nerede? | Kayıptaki etiketi |
|---|---|
| Etiketi açılmış bir binanın ayak izi içinde | O binanın hasar sınıfı |
| Etiketi açılmamış bir binanın ayak izi içinde | Yok sayılır (`ignore_index = 255`) |
| Hiçbir bina ayak izinin içinde değil | Arka plan |

**Gerekçe:** Görev ayak izine koşullu. Afet öncesi bina ayak izleri gerçek bir afette de bilinir (açık bina envanterleri), bu yüzden "burada bina yok" bilgisi etiket bütçesine sayılmaz. Ayak izi çakışmaları ve çok küçük binalar için kurallar `data_summary.md` Bölüm 4'te.

### Bina düzeyi tahmin
1. Ayak izi içindeki her pikselde hasarsız, hasarlı ve yıkılmış olasılıkları alınır. Arka plan olasılığı dışarıda bırakılır ve üçü yeniden normalize edilir.
2. Bu olasılıklar binanın bütün piksellerinde ortalanır. En büyük olan, binanın sınıfı olur.
3. Varsayılan budur. P1'de çoğunluk oyu ve sınıf ağırlıklı oyla karşılaştırılır; seçilen yöntem sonra değişmez.

### Seçim puanları
- **Entropi:** Aynı normalize olasılıklardan piksel entropilerinin bina içindeki ortalaması. Toplam kullanılmaz; yoksa büyük binalar sırf çok piksel içerdiği için avantajlı olur.
- **k-center:** Bölüm 3'te tanımlanan bina özellik vektörleri üzerinde açgözlü (greedy) k-center.

---

## 6. İstatistik ve yeterlilik ölçütleri

### Karşılaştırma
- **Birincil karşılaştırma:** Δ = (strateji − rastgele), %5 bütçede yıkılmış recall.
- **Eşleştirme:** Her tohumda kollar aynı başlangıç binalarını ve aynı model tohumunu kullanır.

### Belirsizlik iki ayrı kaynaktan raporlanır
1. **Tohum değişkenliği:** Her tohumdaki Δ; ortalama, standart sapma, en küçük ve en büyük değer. Asgari planda 3 tohum var. Bu, farkın yönünü ve büyüklüğünü kestirmek için bir başlangıçtır; kesinlik iddiası bunun üzerine kurulmaz.
2. **Test örneklemesi:** Bağımsız birim test bloklarıdır. Bloklar yerine koyarak 10.000 kez yeniden örneklenir (blok bootstrap). Her örneklemde tohum ortalamalı Δ hesaplanır ve %95 güven aralığı çıkarılır.

### Karar kuralı ve raporlama
- İki strateji rastgeleyle karşılaştırıldığı için güven aralıkları Bonferroni düzeltmesiyle %97,5 düzeyinde hesaplanır.
- **Karar kuralı:** Bir strateji için H1 ancak üç koşul birlikte sağlanırsa "desteklendi" denir. Aksi halde "desteklenmedi" denir. Her iki durumda da etki büyüklüğü (yüzde puan) verilir.
  - (a) Tohum ortalamalı Δ'nın %97,5 blok bootstrap güven aralığının alt sınırı sıfırın üstünde.
  - (b) Δ bütün tohumlarda pozitif.
  - (c) Stratejinin yıkılmış kesinliği, tohum ortalamasıyla, rastgele kolunkinden en fazla 3 puan düşük (danışman revizyonu, 9 Kasım; ana deneyden önce eklendi, `EXPERIMENT_PROTOCOL.md` Bölüm 7).

  Koşul (b), bootstrap'ın yakalamadığı eğitim rastgeleliğini karara katar. Koşul (c), recall artışının yanlış alarm pahasına elde edilmesini dışlar.
- **Ek raporlar:** AULC (%1–%5), karışıklık matrisleri, her tohumun eğrisi.

### Yeterlilik ölçütleri
F1'de kontrol edilir; sağlanmazsa bölme yeniden tasarlanır. Hedefler:
- **Testte en az 300 yıkılmış bina.** Recall %50 civarındaysa binom güven aralığının yarı genişliği yaklaşık ±6 puan olur.
- **En az 15 bağımsız test bloğu,** böylece blok bootstrap anlamlı olur. Yıkılmış recall'a yalnız yıkılmış içeren bloklar katkı verdiği için bu bloklarla sayılır.
- **En az 2 şehir.**

Veri bu hedeflere izin vermiyorsa ulaşılan değerler ve doğurduğu sınırlılık açıkça yazılır. **F1 sonucu:** 450 yıkılmış, yıkılmış içeren 23 blok (toplam 34), 7 yerleşim.

---

## 7. RQ2 ve RQ3 koşul tasarımı

### RQ2: kaynak havuzları (keşif)
- **Havuzlar:**
  - Deprem (Türkiye hariç): Haiti 2021, Fas 2023, Noto 2024
  - Deprem dışı: diğer olaylar
  - Tümü
- **Eşitleme:** Havuzlar bina sayısında eşitlenir (en küçük havuza alt örnekleme). Eşitlenemeyen farklar raporlanır.
- **Havuz özellikleri tablosu:** olay sayısı, karo sayısı, sınıf başına bina, sensörler ve çözünürlük.
- **Maliyet uyarısı:** Her havuz için önceden eğitilmiş omurgadan tam eğitim gerekir. Bu, en pahalı ikincil deneydir. 3 havuz × 3 tohum = 9 tam eğitim; "tümü, tam boyut" referansı hazır modelle karşılanır.
  - BRIGHT'ın tam eğitimi 50.000 iterasyon. Tek bir T4'te bu, haftalık ücretsiz kotayı tek başına aşabilir.
  - F2 ölçümünden sonra üç seçenekten biri seçilir: U-Net ve kısaltılmış eğitimle küçültmek, tohum sayısını azaltmak ya da RQ2'yi çıkarmak.
  - **F3 kararı:** Küçültmek. U-Net yerine DamageFormer kullanılır; gerekçe ve maliyet `EXPERIMENT_PROTOCOL.md` Bölüm 8 ve 9'da.
- **Test:** Türkiye'de sıfır örnekli ve %5 rastgele etiketle.

### RQ3: optik yokluğu
| Koşul | Eğitimdeki girdi | Testteki girdi | Başlangıç ağırlığı |
|---|---|---|---|
| K1 Füzyon | optik + SAR | optik + SAR | sıfır örnekli BRIGHT modeli |
| K2 Optiksiz ince ayar | SAR; optik girdi her zaman sıfır | SAR; optik sıfır | sıfır örnekli BRIGHT modeli |
| K3 Modality dropout | optik + SAR; optik p olasılıkla sıfırlanır (p F3'te) | SAR; optik sıfır | sıfır örnekli BRIGHT modeli |
| K4 Testte optik sıfırlama | K1 modeli (yeniden eğitim yok) | SAR; optik sıfır | K1 |

- Bütün koşullar aynı başlangıç ağırlığından ve aynı veriyle eğitilir. K2 ile K3 yalnız optiğin sıfırlanma olasılığında ayrışır (1 ve p).
- "Sıfır" = normalize edilmiş uzayda sıfır tensör.
- Bina sınırları test sırasında da verildiği için, optik kapatıldığında modelin binayı bulma yeteneği kaybolsa bile değerlendirme etkilenmez. Ölçülen şey yalnızca hasar sınıflandırmasındaki kayıptır.

---

## 8. Değişmez kalite kuralları

1. **Test blokları dondurulmuştur.** Sorgu, eşik, kayıp, eğitim miktarı ve kaynak seçimi test etiketlerini asla görmez.
2. **Kollar yalnız seçim stratejisinde ayrışır.** Başlangıç binaları, model, kayıp fonksiyonu, veri artırma, optimizer, eğitim miktarı ve son ağırlık kuralı aynıdır.
3. **Türkiye'de açılan her etiket bütçeden sayılır.** Türkiye'de gizli doğrulama seti yoktur.
4. **Her koşu kayıt altında:** konfigürasyon, tohum, manifest hash'i, git commit'i (kaydedilmemiş değişiklik varsa bu da), kütüphane sürümleri ve GPU adıyla `experiments.csv` dosyasına yazılır.
5. **Birimler karıştırılmaz.** Bina sayısı, bina pikseli ve karo sayısı ayrı raporlanır.
6. **"İlk kez" denmez.** Katkı, en yakın çalışmalarla farkı belirtilerek dar ve kanıtlanabilir biçimde yazılır.
7. **Ham veri repoya girmez.** Lisans: optik ve etiketler CC BY-NC 4.0, SAR CC BY 4.0.

---

## 9. Bölüm A: 2209-A başvurusu (27 Ekim – 23 Kasım 2026)

Her fazın "bitti" ölçütleri sağlanmadan sonraki faza geçilmez. Çıktıları yürütücü onaylar.

Takvim 1 Kasım'da sıkıştırıldı; güncel tarihler aşağıda ve `PROGRESS.md` dosyasında. Danışman taslağı okuyup revizyon vereceği için form iki parça halinde erken gönderilir.

### F0 · Hazırlık (27 Ekim – 2 Kasım)
- ARBİS kaydı
- Kaggle telefon doğrulaması ve haftalık GPU kotasının not edilmesi
- Danışmana 11 Kasım 17:30 onay tarihinin bildirilmesi
- 2209-A başvuru formunun TÜBİTAK sayfasından indirilmesi (repo dışında tutulur, kişisel bilgi içerir)
- Repo ve yol haritası

**Bitti:** ARBİS tamam, Kaggle'da GPU açılıyor, form alanları elimizde.

### F1 · Veri pilotu (1–2 Kasım)
1. Türkiye bina etiketlerini (instance sürümü), hedef maskeleri ve karoların konum bilgisini indir.
   - **Kaynak:** BRIGHT Zenodo kaydı 14619797'nin güncel sürümü 2.4 (kayıt 20072020).
     - Instance etiketleri: `cvprw26_trainval_instance_labels.zip` (31,2 MB, COCO biçimi)
     - Piksel etiketleri: `target.zip` (47,6 MB)
     - Görüntüler: `pre-event.zip` (8,0 GB) ve `post-event.zip` (3,3 GB)
   - Instance etiketlerinde, 2026 yarışmasının gizli tuttuğu holdout karoları yok (Noto'da 79 karonun 9'u). Türkiye'deki 1.114 − 1.001 = 113 karoluk fark bundan kaynaklanıyor (F1'de doğrulandı).
   - Hazır modellerin varlığı doğrulandı: Türkiye ve Noto için, onları hiç görmemiş DamageFormer ve U-Net modelleri Zenodo 15349462'de.
2. Sınıf kodlarını ve etiket biçimini dosyadan oku. Dönüşüm tablosunu yaz.
3. Bina birimini netleştir: karo sınırında bölünen binalar, çakışan ayak izleri, çok küçük binalar.
4. Karo ve bina bazında sınıf sayımlarını çıkar; kaynak olaylar için de (RQ2 havuz tablosu).
5. Coğrafi blokları ve tamponu kur. Blokları yıkılmış oranına göre tabakalı dağıtarak aday havuzu ve test bölmelerini oluştur. Testte birden fazla şehir olsun.
6. Yeterlilik ölçütlerini (Bölüm 6) kontrol et.

**Çıktılar:**
- `scripts/` altında sayım ve blok betikleri
- `docs/data_summary.md`
- blok haritası (PNG)
- `splits/split_manifest.csv` ve hash'i

**Bitti:**
- Sayılar betikle yeniden üretilebiliyor.
- 1.001 karo / 119.714 bina iddiası doğrulandı ya da düzeltildi.
- Sınıf kodları sabitlendi.
- Yeterlilik ölçütleri sağlandı, sağlanamadıysa nedeni yazıldı.

### F2 · Hesaplama pilotu (2–3 Kasım)
1. Kaggle notebook'u: BRIGHT kodu, Türkiye görüntüleri, hazır sıfır örnekli model. Veriler bir kez özel Kaggle veri setine kaydedilir. Sınırlar: veri seti başına 200 GB, en fazla 50 üst düzey dosya.
2. Hazır modeli BRIGHT'ın kendi Türkiye testinde çalıştırıp makaleyle karşılaştır (DamageFormer sıfır örnekli mIoU 37,20). Ardından bizim test bloklarımızda bina düzeyinde ölç.
3. Ölç:
   - kısa ince ayarda iterasyon süresi ve en yüksek bellek
   - aday havuzunun tamamında bir tahmin geçişinin süresi
   - checkpoint kaydetme süresi
   - tek T4 ile iki T4'ün karşılaştırması: her GPU'da bir koşu olmak üzere iki koşu aynı anda çalışabiliyor mu? Kotadan ne kadar düşüyor? 2022 tarihli bir Kaggle personel mesajına göre T4×2 saatte bir saat kota harcıyor; doğrulamak için kota sayfasına koşudan önce ve sonra bakılır.
   - fp32 ile karışık hassasiyetin (fp16) karşılaştırması: T4'te Tensor Core var, karışık hassasiyet belirgin hız kazandırabilir.
4. Devam etme yolunu bir kez dene:
   - Uzun koşular arka planda "Save & Run All" sürümü olarak çalışır. Etkileşimli oturum boşta kalınca kapanabilir (Kaggle'ın sayfaları 20 ya da 60 dakika diyor).
   - Kesintide, bir önceki sürümün çıktısındaki checkpoint'ten devam edilir.

**Çıktılar:**
- `notebooks/f2_data_prep.ipynb`, `f2_pilot.ipynb`, `f2_resume_check.ipynb` (`notebooks/build_notebooks.py` üretir)
- pilot sonuç tablosu ve ölçülen süreler: `docs/compute_pilot.md`
- `requirements.txt`

**Bitti:** Yeniden üretim makaleyle tutarlı; fark varsa nedeni yazılı. Süreler F3'teki koşu matrisine girecek biçimde ölçüldü.

**B planı:** Hazır model yüklenemezse kısa bir U-Net başlangıç çizgisi.

### F3 · Deney protokolü (2–3 Kasım)
`docs/EXPERIMENT_PROTOCOL.md` yazılır:
- Bölüm 3'teki açık kararların hepsi sayıyla kesinleşir: tur başına eğitim miktarı kuralı, hibrit tetik eşikleri, k-center katmanı, dropout olasılığı p.
- **Blok bootstrap duyarlılık analizi:** Test blokları 2×2 birleştirilerek (≈2 km) bootstrap tekrarlanır. Gerekçe (F1): bazı test blokları bitişik, testteki 450 yıkılmışın %40'ı da iki blokta.
- **Tam koşu matrisi, tek tablo:** her deney, kol, tohum ve tur. Her biri için eğitim adımı, havuz tahmin geçişi ve checkpoint yükü. RQ2'nin tam eğitimleri ve RQ3 koşulları da dahil.
- **GPU saati tahmini:** asgari plan ve her genişletme için ayrı ayrı, %30 ek payla.

**Bitti:** Her araştırma sorusu bir deneye, bir ölçüte ve bir karar kuralına bağlı. Asgari plan kotaya rahatça sığıyor; genişletmelerin maliyeti biliniyor.

### F4 · Proje yönetimi (4–5 Kasım)
- **İş paketleri:** 1.–12. aylar. Asgari plan çekirdeği oluşturur. Her iş paketinin başarı ölçütü ve katkı yüzdesi var; toplam 100. Literatür, rapor, paylaşım ve malzeme alımı ayrı iş paketi değil.
- **Risk ve B planı tablosu:** Genişletmeler kısaltılabilir kısımlar olarak yazılır.
- **Bütçe:** en fazla 12.000 TL, her kalemin gerekçesi. Konferans, yayın, konaklama ve yemek giderleri yazılamaz.
- **Yaygın etki:** üç kategori (bilimsel, ekonomik/sosyal, yeni proje).
- **Araştırma olanakları:** kişisel bilgisayar, bulut GPU, açık veri ve kod.

**F4 sonucu (3 Kasım):** `project_management.md`. Beş iş paketi (Ay 1–12), sekiz risk, 8.500 TL bütçe, yaygın etki.

### F5 · Form metinleri (3–5 Kasım)
Bölüm numaraları indirilen formdan alınır. Danışmana iki parça halinde gider:
- **1. parça (3 Kasım akşamı):** özet, amaç, özgün değer, literatür, kaynakça. Kaynakça bilerek erken gider.
- **2. parça (5 Kasım akşamı):** yöntem, iş planı, riskler, bütçe gerekçesi, yaygın etki, beyan satırı.

**Kaynakça kuralı:** Uydurma kaynağa sıfır tolerans. Danışmana göre geçen dönem onay alan birçok proje bu yüzden reddedildi.
- Açılıp okunmamış kaynak girmez.
- Her DOI Crossref'te çözülür; başlık ve yazarlar birebir eşleşir.
- Kaynağa dayandırılan cümle kaynakta gerçekten bulunur. Sayılar tam metinden alınır.

Her bölüm ayrı yazılır ve onaylanır. **Bitti (her bölüm için):**
- en az 350 karakter
- rakamlar F1–F4 ile birebir aynı
- her kaynağın DOI'si doğrulanmış
- marka adları öne çıkarılmamış
- sonuç vaadi yok

### F6 · Danışman revizyonları ve kalite kontrolü (6–8 Kasım)
- Danışmanın revizyonları işlenir.
- **Kaynak doğrulama tablosu** danışmana verilir: kaynak, DOI bağlantısı, dayandığı cümle, nereden doğrulandığı (tam metin ya da özet).
- Tutarlılık matrisi: araştırma sorusu ↔ hedef ↔ yöntem ↔ iş paketi ↔ başarı ölçütü ↔ risk ↔ yaygın etki
- Karakter sayımı, DOI ve link kontrolü
- 35/25/20/20 kriterlerine göre hakem gözüyle okuma
- Danışman okuması

### F7 · TYBS (9–10 Kasım)
Giriş, önizleme PDF'inin kontrolü, gönderim en geç 10 Kasım. Danışman onayı 11 Kasım 17:30'a kadar.

### F8 · Kurum e-imzası (16–23 Kasım)
Takip edilir.

---

## 10. Bölüm B: Proje yürütme (Kasım 2026 – 2027)

2209-A proje süresi sonuçların ilanından itibaren 12 aydır; ilan muhtemelen Mayıs 2027'de. Bitirme kapsamındaki çalışma Kasım 2026'da başlar.

**F4 kararı (3 Kasım):** Formdaki çalışma takvimi bütün araştırmayı göreli aylarla (Ay 1–12) kapsar. Başvurudaki ön çalışma F1–F2 sonuçlarıdır. İş paketleri, aylar ve başarı ölçütleri `project_management.md`'de.

**Aralık sonu hedefi (Emirhan, 3 Kasım): proje elle tutulur hale gelir.** 31 Aralık 2026'ya kadar:
1. P0 bitti: zincir tek komutla çalışıyor, testler geçiyor.
2. P1 bitti: alt ve üst sınır (3 tohum) bizim test bölgemizde ölçüldü; Noto'da beş ayar donduruldu.
3. P3'ün 1. adımı: tek tohumla üç kol, %1'den %5'e uçtan uca koştu. Bu bir ön eğridir; H1 kararı 3 tohumla (Ocak – Nisan) verilir.
4. Test bölgesinin ilk statik haritası: gerçek sınıf, sıfır örnekli ve üst sınır modellerinin tahminleri.

Kota (P0 oranlarıyla, 4 Kasım kararlarından sonra): P1 79,1 + tek tohumun çekirdeği 13,3 ≈ 92 kota saati, yani yaklaşık 3,1 haftalık kota. Aralık'taki yaklaşık 4 haftaya sığıyor ama payı az; en uzun iş, iki oturuma bölünen 3 epoch'luk üst sınır.

### P0 · Altyapı (Kasım ortası – Aralık başı 2026) → İP1
**Durum: bitti (4 Kasım 2026, Emirhan onayladı).** Ayrıntılar `PROGRESS.md`'de.

- Veri yükleyici, manifest ve eğitim maskesi üretimi (Bölüm 5)
- Ölçüm modülü: bina düzeyi recall, precision, F1, karışıklık matrisi, mIoU, AULC. Elle hesaplanmış oyuncak örnekte doğrulanır.
- İstatistik modülü: blok bootstrap, Bonferroni düzeltmeli güven aralıkları ve Bölüm 6'daki karar kuralı
- YAML konfigürasyon, tohum yönetimi, `experiments.csv`
- **Koşu kaydı ve kaldığı yerden devam:**
  - Her koşunun sabit bir kimliği var. Durum ayrı bir alanda değil, tur dosyalarında: sonuç dosyası varsa tur bitmiş, ara kayıt ya da eğitilmiş ağırlık varsa kesilmiş demektir. Kesilen koşu aynı kimlikle, kaldığı batch'ten devam eder (P0'da testle gösterildi).
  - Checkpoint şunları içerir: model, optimizer, AMP ölçekleyicisi, adım sayısı ve rastgelelik durumu. Öğrenme oranı sabit olduğu için planlayıcı yok. Her turda seçilen bina kimlikleri ayrı dosyalarda tutulur.
  - Checkpoint önce geçici adla yazılıp sonra yerine taşınır; böylece yarım dosya kalmaz.
  - Günlük CSV'de tutulur; ayrı bir deney takip servisi gerekmez.

**Bitti:** Eğitim → tahmin → bina ölçümü → kayıt zinciri tek komutla çalışıyor. Ölçüm modülü oyuncak örnekte doğru.

### P1 · Başlangıç çizgileri (Aralık 2026, ilk yarı) → İP2
- Alt sınır: sıfır örnekli model, bizim test bloklarımızda
- Üst sınır: aday havuzunun tamamıyla ince ayar, 3 epoch, 3 tohum
- Bina düzeyine aktarım yöntemi, arka plan maskesi ve kayıpta sınıf ağırlığı kararı: Noto'da verilir ve dondurulur (aktarım: yalnız tahminlerle, ızgarada seçilen ayarda yeniden sınanır; maske ve kayıp: eğitimle, 3 tohum)
- Vekil hedef denemeleri (Noto, 3 tohum): eğitim miktarı kuralı ve ince ayar verisi (yalnız hedef / kaynak karışık) seçilir ve dondurulur. Ayrıca her bütçede ince ayarlı modelin sıfır örnekli modelden kötü olmadığı burada kontrol edilir

**Bitti:** Alt ve üst sınır belli. Aktarım yöntemi donduruldu.

### P2 · Kaynak havuzları, keşif (genişletme 5) → İP4 (ek analiz)
Bölüm 7'deki tasarım. **Bitti:** Havuz farkları ve havuz özellikleri tablosu raporlandı.

### P3 · Aktif öğrenme, ana deney (1. adım Aralık 2026; asıl deney Ocak – Nisan 2027) → İP3
1. Bir tohumla bütün döngüyü uçtan uca çalıştır, hataları ayıkla.
2. Asgari planı tamamla: 3 strateji × 3 tohum, %1 → %5.
3. Genişletmeleri Bölüm 2'deki sırayla ekle.
4. Analiz: Bölüm 6.
5. Hata analizi (GPU gerektirmez; P0'da eklendi, 4 Kasım): kaçan yıkılmış binalar bina boyutuna, karo kenarına yakınlığa ve hasarlı–yıkılmış karışmasına göre incelenir. Veri, her turda kaydedilen bina düzeyi tahminler.

Oturum düşmesine karşı her turun checkpoint'i ve sonucu hemen kaydedilir; döngü kaldığı yerden devam edebilir.

**Bitti:** Asgari plan aynı koşullarda tamamlandı. H1, Bölüm 6'daki karar kuralıyla raporlandı.

### P4 · Optik yokluğu (genişletme 3 ve 7) → İP4
Bölüm 7'deki dört koşul. **Bitti:** Her koşul ayrı satırda; eğitim girdisi, test girdisi ve başlangıç ağırlığıyla raporlandı.

### P5 · Hasar haritası prototipi (ilk statik harita Aralık 2026; son hali Mayıs – Haziran 2027) → İP5
- Test bloklarındaki binalar GeoJSON olarak dışa aktarılır: gerçek sınıf, tahmin, belirsizlik.
- MapLibre ile tek sayfalık harita, Vercel'de yayın. Yalnız test bölgesi gösterilir; lisans atıfları eksiksiz.

### P6 · Yazım (sürekli; yoğun dönem Haziran 2027)
- Bitirme raporu, bildiri, 2209-A sonuç raporu
- Repo herkese açılmadan önce: README ve tekrar çalıştırma talimatı

---

## 11. Riskler ve B planları

F4'te güncellendi. Güncel tablo ve çıkarılan riskler `project_management.md` Bölüm 2'de.

---

## 12. Yeniden üretilebilirlik standardı

- **Kod:** Her deney bir git commit'ine bağlı.
- **Konfigürasyon:** Tek YAML dosyası.
- **Veri:** `split_manifest.csv`, hash'i ve BRIGHT sürüm numarası (şu an Zenodo 2.4).
- **Rastgelelik:** Model başlangıcı, minibatch sırası ve sorgu için ayrı tohumlar.
- **Günlük:** `experiments.csv`.
- **Kararlar:** `docs/decisions/NNN-title.md`.
