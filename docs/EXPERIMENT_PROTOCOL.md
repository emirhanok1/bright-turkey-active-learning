# Deney Protokolü (F3)

**Tarih:** 3 Kasım 2026.

**Dayanaklar:**
- `ROADMAP.md` (tek plan kaynağı)
- Kararlar 002–004
- F1 (`data_summary.md`), F2 (`compute_pilot.md`)
- BRIGHT kodu, commit `5926914`

Bu belge, ROADMAP Bölüm 3'teki açık kararları sayıyla sabitler. Bazı kararlar P1'de vekil hedefte (Noto) veya Türkiye dışı verilerde seçilir. Bunların aday kümesi ve seçim ölçütü burada önceden yazılır; seçilen değer P1'de dondurulur ve sonra değişmez.

GPU saatleri `scripts/estimate_gpu_hours.py` ile hesaplandı (Bölüm 9).

---

## 1. Veri ve birimler
| | Aday havuzu (P) | Test (T) |
|---|---|---|
| Karo | 781 (12'sinde kullanılabilir bina yok) | 220 |
| Bina (hasarsız / hasarlı / yıkılmış) | 84.668 (81.290 / 2.099 / 1.279) | 26.326 (25.105 / 771 / 450) |
| Blok | — | 34 (yıkılmış içeren 23) |

- **Kullanılan binalar:** Tampondaki binalar ve pikseli olmayan binalar ne havuza ne teste girer (`split_manifest.csv`). 2026 yarışmasının holdout'u olan 113 karo manifestte yok. Bunlar yalnız makaleyle kıyas için zero-shot mIoU'ya girer.
- **Seçim birimi:** Bina örneği. Karo sınırında bölünen bina, her karoda ayrı örnektir (F1).
- **Bütçeler:** Bütçe = round(k/100 × N_P) bina.

| Tur | 0 (başlangıç) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Bütçe | %1 | %2 | %3 | %4 | %5 |
| Etiketli bina (N_L) | 847 | 1.693 | 2.540 | 3.387 | 4.233 |
| Sorgu büyüklüğü | — | 846 | 847 | 847 | 846 |

## 2. Model ve eğitim (bütün kollarda aynı)
| Ayar | Değer | Gerekçe |
|---|---|---|
| Model | DamageFormer. Başlangıç: `ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth`, katı (strict) yükleme | ROADMAP Bölüm 3. U-Net yalnız zero-shot kontrol olarak raporlanır |
| Kayıp | BRIGHT kaybı: hasar CE + 0,75 × hasar Lovász + konum CE + 0,5 × konum Lovász. Dört terimde de 255 yok sayılır. Konum hedefi hasar maskesinden türetilir | BRIGHT'ın hasar CE teriminde `ignore_index` yok; maskeli eğitimde şart |
| Optimizer | AdamW, öğrenme oranı 1e-4, ağırlık azaltma 5e-3, sabit öğrenme oranı | BRIGHT'ın one-shot ince ayar betiğiyle aynı (zamanlayıcı yok) |
| Turlar arası | Model, optimizer ve AMP ölçekleyicisi bir önceki turdan devam eder (warm-start) | ROADMAP Bölüm 3 |
| Hassasiyet | Eğitim ve havuz tahmini fp16 (AMP); test değerlendirmesi fp32 | F2: fp16 eğitimi 2,9 kat hızlı. Bina etiketleri fp32 ile %99,95 aynı. Birincil ölçüt F2'deki alt sınırla aynı hassasiyette ölçülür |
| Batch ve kırpıntı | Batch 4, gradyan biriktirme yok; kırpıntı 640 × 640 | F2: batch 8 belleğe sığmıyor. Biriktirme örnek başına maliyeti ve BatchNorm istatistiklerini değiştirmez; eğitim miktarı örnek sayısıyla tanımlanır |
| Veri artırma | BRIGHT'ınki: yatay ve dikey çevirme (her biri 0,5 olasılıkla), 90°'nin katlarıyla döndürme (BRIGHT kodundaki gibi k ∈ {1, 2, 3}) | Aynı ön işlem, makaleyle karşılaştırılabilirlik |
| Kırpıntı seçimi | Etiketli kümeden düzgün rastgele bir bina seçilir; kırpıntı, o binanın alan merkezini içeren rastgele bir 640 × 640 pencere olur | Seyrek etikette rastgele kırpıntıların çoğunda etiketli bina olmaz. Böylece eğitim miktarı etiketli bina sayısına bağlanır. BRIGHT'ın sınıf oranı kuralı (`cat_max_ratio`) kullanılmaz |
| Eğitim maskesi | ROADMAP Bölüm 5. Etiketi açılmamış her ayak izi, tampondakiler dahil, 255 olur. Çakışma: pikseli kapsayan açılmış binalar tek bir sınıfta birleşiyorsa piksel o sınıfı alır, birleşmiyorsa 255 olur; açılmamış binalar bu kararı değiştirmez (`data_summary.md` Bölüm 4'teki öneri; P0'da uygulandı) | Görev ayak izine koşullu |
| Kaynak karışık ince ayar | Örneklerin ρ kadarı kaynak olay karolarından (tam etiketli, BRIGHT'ın rastgele kırpıntısıyla) | Aday ρ ∈ {0; 0,5}, P1'de seçilir (Bölüm 4) |

## 3. Tur başına eğitim miktarı
**Kural:** Bir turdaki eğitim örneği sayısı S = min(20.000, E × N_L); iterasyon = S / 4.
- S, 4'ün katına aşağı yuvarlanır (ör. 2 × 847 = 1.694 → 1.692). Fark en fazla 3 örnek; bütün kollar aynı N_L'yi gördüğü için eşitlik bozulmaz (P0'da eklendi).
- Turun bütün örnekleri baştan bir plan olarak, (eğitim tohumu, tur) çiftinden üretilir. Kesilen tur, planın kaldığı yerinden aynı örneklerle devam eder (P0'da test edildi).
- N_L her turda bütün kollarda aynı olduğu için kollar aynı miktarda eğitilir.
- Üst sınır 20.000 örnek, yani 5.000 iterasyon. Bu, T4'te yaklaşık 78 dakika.

| E | Tur 0 | Tur 1 | Tur 2 | Tur 3 | Tur 4 | Bir kolun toplamı |
|---|---|---|---|---|---|---|
| 2 | 1.694 | 3.386 | 5.080 | 6.774 | 8.466 | 25.400 |
| 5 | 4.235 | 8.465 | 12.700 | 16.935 | 20.000 | 62.335 |
| 10 | 8.470 | 16.930 | 20.000 | 20.000 | 20.000 | 85.400 |

**Adaylar:** E ∈ {2, 5, 10}. Seçim P1'de Noto vekil hedefinde yapılır (Bölüm 4).

## 4. P1'de seçilip dondurulacaklar
**Noto vekil hedefi:**
- Noto'nun instance etiketli 70 karosu F1'in kurallarıyla bölündü (P0, 3 Kasım; `scripts/make_noto_split.py`, `splits/noto_split_manifest.csv`, harita `docs/img/noto_block_map.png`). 100 m tampon ve "test payı hem binalarda hem yıkılmışlarda %20–30" kuralı aynen kaldı. Veri yüzünden iki değişiklik zorunlu oldu:
  - **Bloklar 2 × 2 karo.** Bloğun işi birbirine yakın, birbirine benzeyen binaları aynı tarafta tutmak; bu yüzden önemli olan bloğun metre cinsinden boyu. Noto karosu 485 m, 2 × 2 blok 0,97 km; Türkiye'deki 3 × 3 blok 0,94–1,08 km. 3 × 3 Noto bloğuyla (1,46 km) kuralları sağlayan hiçbir test kümesi yok (bütün alt kümeler denendi).
  - **Test blokları tam aramayla seçildi.** Yıkılmış binaların %46'sı tek bir karoda. 11 aday blokla F1'in tabakalı çekimi kabul edilebilir bir kümeye ulaşamıyor. Bu yüzden bütün blok kümeleri kurallarla denendi: kuralları sağlayan tek bir küme var, seçimde tohumun etkisi yok. Kurallar yalnız etiket sayılarına bakar, hiçbir model çıktısına bakmaz.
  - **Sonuç:** Test 14 karo, 2.072 bina (%29,7), 169 yıkılmış (%21,4). Havuz, tampondan sonra 4.132 bina, 558 yıkılmış. Tampon 766 bina, sıfır pikselli 11 bina. Yıkılmışların yoğunlaştığı blok havuzda; test onun güneyindeki ve doğusundaki dört blok. Tampon, ham enlem-boylamdan bağımsız hesapla doğrulandı: 100 m içindeki her havuz binası tamponda, dışındaki hiçbiri değil.
- Türkiye ile aynı mutlak etiket sayıları kullanılır: 847 → 1.693 → 2.540. Bunlar Türkiye'nin %1–%3'üne karşılık gelir. Noto havuzu 4.132 bina olduğundan %5'e (4.233) gitmek mümkün değil; 2.540 etiket havuzun %61'i. Noto'da kol yalnız rastgele seçim; rastgele seçimde etiketli kümenin sınıf dağılımı havuz payına bağlı değil, eğitim miktarı da mutlak etiket sayısına bağlı (S = min(20.000, E·N_L)).
- Kol olarak yalnız rastgele seçim kullanılır. Başlangıç modeli Noto'yu görmemiş hazır DamageFormer'dır.
- Kaynak karolar Türkiye ve Noto dışındaki olaylardan alınır. Türkiye etiketleri bu kararlara hiç girmez.
- **Sınırlılık:** Noto'da yıkılmış oranı yaklaşık %11, Türkiye'de %1,5. Vekil hedef yalnız kaba kararlar için kullanılır.

| Karar | Adaylar | Nerede | Seçim ölçütü |
|---|---|---|---|
| Eğitim miktarı E | 2, 5, 10 | Noto, 2 tohum | 3. turdaki (N_L = 2.540) Noto test yıkılmış recall'ı, tohum ortalaması. Bir aday daha ucuz bir adaydan 2 puandan az iyiyse ucuz olan seçilir |
| Kaynak karışımı ρ | 0; 0,5 | Noto, aynı ızgara (E × ρ × 2 tohum) | Aynı ölçüt; fark 2 puandan azsa ρ = 0 |
| Arka plan pikselleri | Kayba dahil (varsayılan) / yok say | Noto, seçilen E ve ρ ile, 2 tohum | Aynı ölçüt; fark 2 puandan azsa varsayılan kalır |
| Bina düzeyine aktarım | Ortalama olasılık (varsayılan) / çoğunluk oyu / sınıf ağırlıklı oy | Noto'nun bina etiketli 70 karosu, Noto'yu görmemiş hazır DamageFormer modeliyle (yalnız tahmin, eğitim yok) | Bina düzeyi makro F1; fark 1 puandan azsa varsayılan kalır |

- **Sınıf ağırlıklı oy:** Her pikselin oyu, o sınıfın kaynak karolardaki (`splits/source_tiles.txt`) piksel sıklığının tersiyle ağırlıklandırılır. Türkiye ve Noto etiketleri bu sıklığa girmez.
- **Aktarım kararı neden Noto'da (P0'da değişti, 3 Kasım):** F3'te bu karar Türkiye dışı olayların doğrulama karolarında verilecekti. P0'da kaynaktan kontrol edildi: BRIGHT'ın doğrulama listeleri (`standard_ML/val`), 2026 yarışmasının holdout listesiyle aynı ve bu karoların hiçbirinde bina etiketi yok. Kontrol 14 olayın hepsinde, sabitlenen BRIGHT commit'indeki listelerle yapıldı. Bu yüzden bina düzeyi ölçüm orada yapılamıyor. Diğer olayların eğitim ve test karoları ise hazır modellerin eğitiminde kullanıldı. Bina etiketi olan ve modelin hiç görmediği tek veri, Noto'yu görmemiş modelle Noto. Böylece P1'in bütün kararları vekil hedefte veriliyor.
- **Kötüleşme kontrolü (ROADMAP P1):** Seçilen ayarla, her turda ince ayarlı model Noto testinde zero-shot modelden kötü olmamalı (yıkılmış recall ve makro F1). Kötüyse ρ = 0,5 seçeneği yeniden değerlendirilir.
- **Eşik gerekçesi:** 2 puan, Noto testindeki 169 yıkılmış binada binom belirsizliğinin altında kalan farkların karar değiştirmemesi için konuldu. Eşitlikte daha ucuz ya da varsayılan seçenek seçilir.
- **Kaynak karolar (P0'da hazırlandı):** `splits/source_tiles.txt`, 1.958 karo. BRIGHT'ın `standard_ML` eğitim ve test listelerinden, Türkiye ve Noto dışında optik görüntüsü Zenodo'da dağıtılan 9 olayın karoları: Bata, Beyrut, Kongo, Haiti, Hawaii, La Palma, Libya, Marshall, Fas. Bunlar hazır modellerin eğitimde gördüğü karolar; amaç unutmayı önlemek. Meksika, Myanmar ve Ukrayna'nın optik görüntüsü dağıtılmıyor ve bina etiketleri yok. Görüntüler ayrı bir Kaggle veri setinde (`bright-v24-sources`); Hugging Face ve Zenodo arşivleri 2.202 dosyanın hepsinde boyut ve CRC32 olarak aynı.

## 5. Aktif öğrenme döngüsü
1. **Tur 0:** Tohum s'nin sorgu tohumuyla havuzdan rastgele 847 bina seçilir. Bu küme ve bu kümeyle eğitilen tur-0 modeli o tohumdaki bütün kollarda ortaktır.
2. **Tur r = 1–4:** Kol, bir önceki turun modeliyle sorgu büyüklüğü kadar bina seçer. Etiketleri açılır. Model S(N_L) örnek eğitilir ve test bloklarında değerlendirilir.
3. Her turun checkpoint'i, seçilen bina kimlikleri ve test sonucu hemen kaydedilir. Döngü kaldığı yerden devam edebilir (F2'de doğrulandı).

**Kollar:**
- **Rastgele:** Etiketsiz havuzdan yerine koymadan, düzgün dağılımla seçer (sorgu tohumu).
- **Entropi:** Ayak izindeki her pikselde arka plan dışarıda bırakılır ve üç sınıf olasılığı yeniden normalize edilir. Puan, bu olasılıkların entropisinin bina içindeki ortalamasıdır. En yüksek puanlılar seçilir; eşitlikte (karo, bina kimliği) sırası.
- **k-center (greedy):**
  - Özellik: DamageFormer'da `clf_2`'den hemen önceki `fusion_layer_3` çıktısı (256 kanal, 1/4 çözünürlük). Kanal sayısı kodla kontrol edildi (1.440 = 96 + 192 + 384 + 768).
  - Bina vektörü: Ayak izi maskesi 4 × 4 ortalama havuzlamayla özellik ızgarasına indirilir; vektör, bu ağırlıklarla alınan ortalamadır. Sonra L2 normalize edilir.
  - Seçim: Merkezler o koldaki bütün etiketli binalarla başlar. Her adımda, merkezlere en yakın uzaklığı en büyük olan etiketsiz bina seçilir (Öklid uzaklığı). Bu, Sener ve Savarese'nin (2018) greedy k-center algoritmasıdır; makalenin karma tamsayılı programlı sağlam sürümü kullanılmaz.
  - P0'da katmanın çıktı boyutu çalışma sırasında kontrol edilir (assert).
- **Hibrit (genişletme 2):** Sorgunun ⌈q/2⌉ kadarı entropiyle, kalanı geri kalan binalardan rastgele seçilir.

**Havuz tahmin geçişi:** Entropi ve k-center için fp16 tahmin geçişi gerekir. Bir geçiş hem olasılıkları hem özellikleri verir. Tur-0 modeli ortak olduğu için ilk geçiş iki kol arasında paylaşılır.

**Tohumlar:**
- Her tohum s için iki ayrı tohum kullanılır:
  - sorgu tohumu = s: başlangıç kümesi ve rastgele kol
  - eğitim tohumu = 100 + s: kırpıntı, veri artırma, minibatch sırası, Swin'in stokastik derinliği
- Model başlangıcı checkpoint'ten geldiği için ayrı bir başlangıç tohumu gerekmez.
- Asgari planda s ∈ {0, 1, 2}, genişletmede {3, 4}.
- cuDNN bit düzeyinde belirlenimci değil. Tohumlar örneklemeyi sabitler, sonuçların bit bit aynı çıkmasını değil.

## 6. Soğuk başlangıç ve hibrit kol tetiği
**F2 bulgusu:** Zero-shot model testte yıkılmış binaların 3/450'sini buluyor. Yıkılmış olasılıkları baştan çok düşük. Bu yüzden entropi sıralaması ilk turlarda yıkılmış binaları öne çıkarmayabilir.

**Tetikler:** Aşağıdakilerden biri olursa hibrit kol genişletme sırasında 1. sıraya çıkar:
- **T1:** Herhangi bir tohumda başlangıç kümesindeki yıkılmış bina sayısı ≤ 5.
  - Havuzdan rastgele 847 binada beklenen değer 12,8, standart sapma 3,5 (hipergeometrik dağılım).
  - ≤ 5 olasılığı tohum başına %1,15; üç tohumun en az birinde %3,4.
- **T2:** Üç tohumun en az ikisinde, entropi kolunun 1. ve 2. sorgularda seçtiği yıkılmış bina sayısının toplamı, aynı tohumdaki rastgele kolunkinden az.

**Kurallar:**
- Tetikler yalnız sorgularla açılan havuz etiketlerine bakar; test etiketlerini görmez.
- Asgari plandaki üç kol her durumda tam koşulur.
- T2'nin tetiklenme olasılığı F2 bulgusu yüzünden yüksek. Hibrit kolun maliyeti Bölüm 9'da (G2).

## 7. Değerlendirme ve istatistik
- **Birincil ölçüt:** %5 bütçede, test bloklarındaki binalarda yıkılmış recall (fp32, ROADMAP Bölüm 5'teki bina tahmini).
- **Her tur değerlendirilir.** Eğriler ve AULC çıkarılır. AULC, yıkılmış recall eğrisinin %1–%5 arasındaki alanıdır: yamuk kuralıyla hesaplanır ve 4'e bölünür, yani recall biriminde verilir.
- **Alt sınır:** zero-shot model, aynı kodla. F2'de DamageFormer'ın yıkılmış recall'ı 0,007 çıktı.
- **Üst sınır:** Bütün havuzla ince ayar: bir epoch, 84.668 örnek, 3 tohum. Aynı eğitim ayarları (Bölüm 2), aynı kırpıntı kuralı.
- **Blok bootstrap (ROADMAP Bölüm 6):**
  - 10.000 yeniden örnekleme, sabit bootstrap tohumu 0.
  - Yıkılmış recall için örneklenen birim, yıkılmış içeren 23 test bloğudur. Yıkılmış içermeyen bloklar bu ölçüte katkı vermez (F1'deki yeterlilik kuralıyla aynı). Diğer ölçütlerde 34 bloğun hepsi örneklenir.
  - Her örneklemede her kol ve tohum için recall, havuzlanmış sayımlardan hesaplanır: yıkılmış doğru sayısı / yıkılmış sayısı. Δ, tohum ortalamalı (strateji − rastgele) farktır.
  - Bonferroni: iki strateji rastgeleyle karşılaştırıldığı için iki yönlü %97,5 güven aralığı alınır. Alt sınır, örneklem dağılımının 1,25'inci yüzdeliğidir.
  - Karar kuralı ROADMAP Bölüm 6'daki gibidir: (a) güven aralığının alt sınırı sıfırın üstünde ve (b) Δ bütün tohumlarda pozitif.
- **2 × 2 blok duyarlılık analizi:**
  - Üst blok = `şehir_(BX // 2)(BY // 2)`. Blok kimliği `şehir_BXBY` biçiminde olduğu için birleştirme ızgaraya oturur (her üst blok yaklaşık 2 km).
  - 27 test üst bloğu çıkıyor; 18'inde yıkılmış var (en az 15 koşulu yine sağlanıyor). Testteki yıkılmışların en fazla %22'si tek bir üst blokta.
  - Bootstrap bu birimlerle tekrarlanır ve birincil sonuçla yan yana verilir.
  - Karar 3 × 3 bloklarla verilir; bu önceden belirlendi. 2 × 2'de koşul (a) sağlanmıyorsa bu sınırlılık olarak yazılır ve iddia buna göre daraltılır.
- **Yan ölçütler:** ROADMAP Bölüm 3.

## 8. RQ2 ve RQ3
**RQ2 (genişletme 5): küçültülmüş tasarım.**
- **F2 ölçümü:** Tam BRIGHT eğitimi tek T4'te 40–52 saat sürüyor. 9 tam eğitim 360–470 T4 saati eder. Bu, asgari planın toplamının yaklaşık 4–5 katı.
- **Karar:** ROADMAP Bölüm 7'deki "küçültmek" seçeneği.
  - Model DamageFormer, ImageNet ağırlıklı Swin omurgasından başlar (BRIGHT'ın kendi eğitimi de buradan başlar).
  - Her havuz için 80.000 örnek (BRIGHT'ın 50.000 × 16 örneklik eğitiminin %10'u), batch 4, fp16.
  - Önce 1 tohum.
  - Havuzlar bina sayısında eşitlenir. "Tümü" havuzu da aynı kısa eğitimle eğitilir; hazır model farklı bir eğitim takvimiyle eğitildiği için referans olarak kullanılmaz.
  - **Test:** Türkiye'de zero-shot ve rastgele %5 etiketle tek turluk ince ayar (S = min(20.000, E × 4.233)).
  - **ROADMAP'ten fark:** ROADMAP U-Net'i öneriyordu. DamageFormer seçildi, çünkü:
    - Örnek başına U-Net'ten yalnız yaklaşık %30 yavaş (F2: 4,28 ve 5,55 örnek/sn).
    - ImageNet ağırlıklı omurgası kısa eğitimde daha hızlı yakınsar.
    - RQ1 ile aynı model ailesinde kalır.
- **Sınırlılık:** Kısa eğitimde havuz farkı yakınsama farkıyla karışabilir. Sonuç keşif olarak, güven aralığı yalnız test blokları üzerinden ve karar kuralı uygulanmadan sunulur.

**RQ3 (genişletme 3 ve 7):**
- **Optik sıfırlama olasılığı p = 0,5 (K3).** Yalnız optik kapatılır; SAR her zaman vardır.
  - Gerekçe: Türkiye'de doğrulama seti olmadığı için p ayarlanmaz.
  - 0,5, modelin iki girdi durumunu eşit sıklıkta görmesini sağlar.
  - Mekanizma ModDrop'taki (Neverova vd., 2016) modalite başına Bernoulli düşürmedir.
- **Bütün havuzla (G3):**
  - K1, P1'deki üst sınır modelidir.
  - K2 ve K3 aynı miktarda eğitilir (bir epoch).
  - K4, K1 modeli test sırasında optik sıfırlanarak ölçülür.
- **%5 bütçede (G7):**
  - K1, K2 ve K3, aynı tohumdaki rastgele kolun %5'lik etiket kümesiyle, zero-shot modelden tek seferde yeniden eğitilir.
  - Örnek sayısı, rastgele kolun turlar boyunca aldığı toplam örnek kadardır.
  - Böylece üç koşul aynı eğitim rejiminde olur. G6 koşulduysa K1, oradaki rastgele kolla ortaktır.
- **H3 karar kuralı:**
  - Tanım: "Yakın ya da iyi" = K3 − K2 ≥ −3 puan (yıkılmış recall).
  - H3 desteklendi sayılırsa iki koşulun ikisi de sağlanır:
    - (a) Farkın %95 blok bootstrap güven aralığının alt sınırı −3 puanın üstünde.
    - (b) Fark bütün tohumlarda −3 puanın üstünde.
  - Gerekçe: Testteki 450 yıkılmışta, %50 civarı recall için tek kolun binom yarı genişliği yaklaşık ±4,6 puan. 3 puan, bu ölçüm hassasiyetinin altındaki farkları "yakın" sayar.

## 9. Tam koşu matrisi ve GPU saati
**Kullanılan oranlar (F2):**
- Eğitim: örnek başına 0,233 sn (DamageFormer, fp16, batch 4). Veri okuma dahil değil.
- Test değerlendirmesi: karo başına 0,729 sn (fp32, duvar saati).
- Havuz geçişi: karo başına 0,407 sn (fp16). Bu bir tahmin: fp16 GPU süresi + fp32'de ölçülen GPU dışı süre.

**Varsayımlar:**
- Noto testi 18 karo varsayıldı; P0'daki bölmede 14 karo çıktı. 18 karoyla hesap temkinli kalıyor: fark 0,03 kota saati (asgari 75,10 yerine 75,07), bu yüzden tablo değiştirilmedi. Aktarım kararı P0'da Noto'nun 70 karosuna taşındı; tablodaki 2.028 karoluk satır üst sınır olarak bırakıldı.
- %30 ek pay.
- Koşular ikişer ikişer yan yana: iki GPU'da 1,82 kat iş hızı ölçüldü. Kota duvar saatiyle 1× düşüyor.
- Haftalık kota 30 saat.
- Tablo, en pahalı aday olan E = 10 ile hesaplandı.

| Plan | Deney | Eğitim örneği | T4 saati | %30 paylı | Kota saati (ikili) | Kümülatif kota saati |
|---|---|---|---|---|---|---|
| Asgari | P1 alt sınır: zero-shot, test | 0 | 0,0 | 0,1 | 0,0 | 0,0 |
| Asgari | P1 üst sınır: bütün havuz, 3 tohum | 254.004 | 16,6 | 21,6 | 11,9 | 11,9 |
| Asgari | P1 bina düzeyine aktarım: kaynak olaylarda tahmin | 0 | 0,4 | 0,5 | 0,3 | 12,2 |
| Asgari | P1 Noto vekil hedef: 3 E × 2 ρ × 2 tohum | 323.840 | 21,1 | 27,5 | 15,1 | 27,3 |
| Asgari | P1 Noto arka plan maskesi: 2 tohum | 90.800 | 5,9 | 7,7 | 4,2 | 31,5 |
| Asgari | P3 çekirdek: 3 kol × 3 tohum, %1→%5 | 717.780 | 50,1 | 65,2 | 35,8 | 67,3 |
| G1 | Tohum 4 ve 5 | 478.520 | 33,4 | 43,4 | 23,9 | 91,2 |
| G2 | Hibrit kol, 3 tohum | 230.790 | 16,3 | 21,2 | 11,6 | 102,8 |
| G3 | RQ3 bütün havuz: K2, K3 × 3 tohum | 508.008 | 33,5 | 43,5 | 23,9 | 126,7 |
| G4 | %7,5–%20 bütçeleri: 3 kol × 3 tohum | 720.000 | 50,4 | 65,5 | 36,0 | 162,7 |
| G5 | RQ2 küçültülmüş: 3 havuz × 1 tohum | 300.000 | 19,7 | 25,6 | 14,1 | 176,8 |
| G6 | %5'te sıfırdan eğitim: 3 kol × 3 tohum | 768.600 | 50,2 | 65,3 | 35,9 | 212,7 |
| G7 | RQ3 %5'te: K1–K3 yeniden eğitim × 3 tohum | 768.600 | 50,4 | 65,5 | 36,0 | 248,7 |

**Sayım ayrıntıları:**
- **P3 çekirdeği, tohum başına:**
  - Ortak tur-0 eğitimi + 3 kol × 4 tur eğitim.
  - 13 test değerlendirmesi (ortak tur 0 + 3 kol × 4 tur).
  - 7 havuz geçişi (ortak tur 0 + entropi ve k-center × 3 tur).
- **G4:** Her kol ve tohum için 4 tur ekler; bu bütçelerde her tur 20.000 örnekle sınırlı.

**Sonuç:**
- **Asgari plan:** Yaklaşık 67 kota saati, yani haftalık kotanın 2,2 haftası. P3'e ayrılan Ocak–Nisan 2027 döneminde kotaya rahatça sığıyor.
- **Bütün genişletmelerle:** Yaklaşık 249 kota saati (8,3 hafta). Bu hesap kâğıt üzerinde. Genişletmeler yine de ROADMAP Bölüm 2'deki sırayla eklenir; kota yetmezse sondan kesilir.
- **P0 deneme koşusunda ölçülen oranlarla (3 Kasım, `--rates p0`):**
  - Eğitim 0,261 sn/örnek (F2'ye göre +%12; gerçek kırpıntı ve veri okuma dahil). Test 0,905 sn/karo (+%24; bina özetleri dahil). Havuz geçişi ve seçim 0,328 sn/karo (−%19).
  - Asgari plan 75,1, bütün genişletmeler 277,5 kota saati (%30 paylı). Paysız ihtiyaç 57,8 / 213,5; yani F3'teki %30 payın yaklaşık yarısı kullanıldı.
  - İkisi de 12 aylık süreye ve haftalık kotaya rahatça sığıyor (bütün genişletmeler 9,3 hafta).
- **E'ye göre P3 çekirdeği:** E = 2'de 17,8, E = 5'te 38,3, E = 10'da 50,1 T4 saati (pay hariç).
- **Oturum sınırı (12 saat):** En uzun tek eğitim, bütün havuzla bir epoch ve yaklaşık 5,5 saat. Bütün eğitimler bu sınırın altında. Kaldığı yerden devam yine de her koşuda kullanılır.
- **Çıktı alanı (20 GB):** Her koşunun yalnız son tam checkpoint'i (793 MB) tutulur. Turların model ağırlıkları değil, bina düzeyi tahminleri saklanır.

## 10. Kayıt
`experiments.csv` dosyasında her koşu ve tur için bir satır tutulur. Sütunlar:
- koşu kimliği, deney, kol, tohum, tur, N_L, eğitim örneği, E, ρ
- konfigürasyon hash'i, git commit'i, manifest SHA-256'sı, BRIGHT commit'i, torch sürümü, GPU
- durum, yıkılmış recall ve diğer ölçütler

Kurallar ROADMAP Bölüm 8 ve P0'da.

## 11. Araştırma sorusu → deney → ölçüt → karar
| Soru | Deney | Ölçüt | Karar kuralı |
|---|---|---|---|
| RQ1 / H1 | P3 çekirdeği (asgari plan) | %5'te test yıkılmış recall'ı; Δ = strateji − rastgele | Bölüm 7: Bonferroni'li %97,5 blok bootstrap alt sınırı > 0 ve Δ bütün tohumlarda > 0 |
| RQ2 / H2 (keşif) | G5 | Zero-shot ve %5 rastgele ince ayarda test yıkılmış recall'ı | Karar kuralı yok; etki büyüklüğü ve blok bootstrap aralığı |
| RQ3 / H3 | G3, G7 | Optik sıfırken test yıkılmış recall'ı; K3 − K2 | Bölüm 8: %95 alt sınır > −3 puan ve bütün tohumlarda > −3 puan |
