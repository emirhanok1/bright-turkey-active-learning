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
| Kayıp | BRIGHT kaybı: hasar CE + 0,75 × hasar Lovász + konum CE + 0,5 × konum Lovász. Dört terimde de 255 yok sayılır. Konum hedefi hasar maskesinden türetilir. Hasar CE'sine sınıf ağırlığı P1'de seçilir (Bölüm 4) | BRIGHT'ın hasar CE teriminde `ignore_index` yok; maskeli eğitimde şart. BRIGHT sınıf ağırlığı kullanmıyor |
| Optimizer | AdamW, öğrenme oranı 1e-5 (P1 kararı, 9 Kasım; ızgara, arka plan ve kayıp ağırlığı koşuları 1e-4 ile yapıldı), ağırlık azaltma 5e-3, sabit öğrenme oranı | BRIGHT'ın one-shot ince ayar betiğiyle aynı (zamanlayıcı yok); öğrenme oranı Bölüm 4'teki kuralla seçildi |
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
- **Sağlama (P1'in ilk adımı):** Noto'yu görmemiş hazır modellerin Noto'daki sıfır örnekli mIoU'su BRIGHT Tablo 10'da DamageFormer 36,37, U-Net 31,02 (makalenin PDF'inde s. 18'deki tablodan okundu, 4 Kasım; aynı tabloda Türkiye 37,20 / 37,82, F2'de birebir yeniden üretilen değerler). `notebooks/p1_noto_aggregation.ipynb` bunları Noto'nun 79 karosunda yeniden üretir; aktarım kararı aynı koşuda verilir (`src/bright_al/noto.py`).
- Kaynak karolar Türkiye ve Noto dışındaki olaylardan alınır. Türkiye etiketleri bu kararlara hiç girmez.
- **Sınırlılık:** Noto'da yıkılmış oranı yaklaşık %11, Türkiye'de %1,5. Vekil hedef yalnız kaba kararlar için kullanılır.

| Karar | Adaylar | Nerede | Seçim ölçütü |
|---|---|---|---|
| Eğitim miktarı E | 2, 5, 10 | Noto, 3 tohum | 3. turdaki (N_L = 2.540) Noto test yıkılmış recall'ı, tohum ortalaması. Bir aday daha ucuz bir adaydan 2 puandan az iyiyse ucuz olan seçilir |
| Kaynak karışımı ρ | 0; 0,5 | Noto, aynı ızgara (E × ρ × 3 tohum) | Aynı ölçüt; fark 2 puandan azsa ρ = 0 |
| Arka plan pikselleri | Kayba dahil (varsayılan) / yok say | Noto, seçilen E ve ρ ile, 3 tohum | Aynı ölçüt; fark 2 puandan azsa varsayılan kalır |
| Kayıpta sınıf ağırlığı | Yok (varsayılan, BRIGHT) / ters karekök sıklık | Noto, seçilen E, ρ ve arka plan ile, 3 tohum | Aynı ölçüt; fark 2 puandan azsa varsayılan kalır |
| Bina düzeyine aktarım | Ortalama olasılık (varsayılan) / çoğunluk oyu / sınıf ağırlıklı oy | Noto'nun bina etiketli 70 karosu, Noto'yu görmemiş hazır DamageFormer modeliyle (yalnız tahmin, eğitim yok); sonra seçilen (E, ρ) ayarının test tahminlerinde yeniden sınanır | Bina düzeyi makro F1; fark 1 puandan azsa varsayılan kalır |

- **Sınıf ağırlıklı oy:** Her pikselin oyu, o sınıfın kaynak karolardaki (`splits/source_tiles.txt`) piksel sıklığının tersiyle ağırlıklandırılır. Türkiye ve Noto etiketleri bu sıklığa girmez. Ağırlıklar (hasarsız, hasarlı, yıkılmış) = (0,0454; 0,6876; 0,2671).
- **Arka plan seçeneği ve kaynak karolar (sonuçlar görülmeden yazıldı, 6 Kasım):** "Yok say" yalnız hedef olay karolarına uygulanır. Kaynak karolar tam BRIGHT etiketiyle kalır; orada her piksel etiketli olduğu için arka planı dışlamayı gerektiren bir belirsizlik yok.
- **Kaynak piksel sayımı (P0, 4 Kasım):** `splits/source_pixel_counts.json`, `scripts/count_source_pixels.py` ile Zenodo v2.4 `target.zip`'ten. 1.958 karo, 2.053.111.808 piksel: arka plan %91,52, hasarsız %6,86, hasarlı %0,45, yıkılmış %1,17. Dosya, karo listesinin SHA-256'sını taşır. Bütün sınıf ağırlıkları bu sayımdan türetilir.
- **Kayıpta sınıf ağırlığı (P0'da eklendi, 4 Kasım):** Yalnız hasar CE terimine uygulanır; Lovász ve konum terimleri değişmez. Ağırlık w_c ∝ 1/√f_c (f_c: kaynak piksel sıklığı), piksel ağırlıklı ortalaması 1 olacak biçimde: (arka plan, hasarsız, hasarlı, yıkılmış) = (0,750; 2,738; 10,660; 6,644). (7 Kasım düzeltmesi: hasarlı ağırlığı önce 10,661 diye yanlış yuvarlanmıştı; kesin değer 10,6605. Kod ağırlığı her zaman piksel sayılarından hesapladığı için hiçbir koşu etkilenmedi.) Düz ters sıklıkta en büyük/en küçük oranı 202 olurdu; az etiketle ince ayarda bu kadar büyük ağırlıklar eğitimi kararsızlaştırabilir, karekök oranı 14'e indirir. Arka plan yok sayılırsa arka plan ağırlığı kullanılmaz. Neden eklendi: P0 deneme koşusunda ince ayarlı modeller hiç yıkılmış bina bulamadı.
- **Aktarım kararı neden Noto'da (P0'da değişti, 3 Kasım):** F3'te bu karar Türkiye dışı olayların doğrulama karolarında verilecekti. P0'da kaynaktan kontrol edildi: BRIGHT'ın doğrulama listeleri (`standard_ML/val`), 2026 yarışmasının holdout listesiyle aynı ve bu karoların hiçbirinde bina etiketi yok. Kontrol 14 olayın hepsinde, sabitlenen BRIGHT commit'indeki listelerle yapıldı. Bu yüzden bina düzeyi ölçüm orada yapılamıyor. Diğer olayların eğitim ve test karoları ise hazır modellerin eğitiminde kullanıldı. Bina etiketi olan ve modelin hiç görmediği tek veri, Noto'yu görmemiş modelle Noto. Böylece P1'in bütün kararları vekil hedefte veriliyor.
- **Kötüleşme kontrolü (ROADMAP P1):** Seçilen ayarla, her turda ince ayarlı model Noto testinde zero-shot modelden kötü olmamalı (yıkılmış recall ve makro F1). Kötüyse ρ = 0,5 seçeneği yeniden değerlendirilir.
- **Izgara kuralı, tam hâli (sonuçlar görülmeden yazıldı, 4 Kasım; `src/bright_al/noto.py`):** Her (E, ρ) hücresi için skor, 3. turdaki (N_L = 2.540) Noto test yıkılmış recall'ının 3 tohum ortalamasıdır. Hücreler maliyet ve varsayılan sırasına dizilir: (2; 0), (2; 0,5), (5; 0), (5; 0,5), (10; 0), (10; 0,5). Seçilen hücre, bu sırada skoru en iyi skordan 2 puandan az düşük olan ilk hücredir. Böylece daha ucuz E ve ρ = 0, en iyiden 2 puandan az gerideyse seçilir; tam 2 puan fark "gerçek fark" sayılır. Arka plan ve kayıp ağırlığı aynı kuralla ikili verilir (varsayılan önce). Her ayarda 3 tohumun hepsi yoksa karar verilmez.
- **Aktarım kararı verildi (P1, 4 Kasım):** Ortalama olasılık kaldı. Bina etiketli karolardaki 6.970 binada makro F1: ortalama 0,3052, çoğunluk 0,3052, ağırlıklı 0,3050. **Sınırlılık:** Noto'yu görmemiş model yıkılmış ve hasarlı binaların hiçbirini bulamadı, bu yüzden karşılaştırmanın ayırt edici gücü yok. Kural gereği varsayılan kaldı.
- **Aktarımın yeniden sınanması (Emirhan onayladı, 6 Kasım; sonuçlar görülmeden yazıldı):** Izgarada (E, ρ) seçildikten sonra, o ayarın 3 tohumunun 3. turdaki Noto test bina tahminlerinde üç yöntem karşılaştırılır. Ölçüt, bina düzeyi makro F1'in 3 tohum ortalaması; bir seçenek ortalama olasılığı en az 1 puan geçmezse ortalama olasılık kalır. Ek GPU gerekmez (`noto.aggregation_table`, `noto.retest_aggregation`). Izgaranın kendisi ortalama olasılıkla değerlendirilir; arka plan ve kayıp ağırlığı kararları bu yeniden sınamanın sonucuyla verilir.
- **Eşik gerekçesi:** 2 puan, Noto testindeki 169 yıkılmış binada binom belirsizliğinin altında kalan farkların karar değiştirmemesi için konuldu. Eşitlikte daha ucuz ya da varsayılan seçenek seçilir.
- **Izgara ve aktarım kararı verildi (7 Kasım, Emirhan onayladı): E = 2, ρ = 0,5, aktarım ağırlıklı oy.**
  - 3 tohum ortalaması yıkılmış recall (E; ρ): (2; 0) %3,55, (2; 0,5) %7,30, (5; 0) %8,09, (5; 0,5) %5,13, (10; 0) %3,35, (10; 0,5) %7,10.
  - **Sınırlılık:** Ayarlar ayırt edilemedi. Hücre ortalamaları arasındaki en büyük fark 4,73 puan, aynı hücrede tohum farkı ortalama 6,51 puan. (2; 0,5) en iyi olduğu için değil, en iyiden 2 puandan az geride kalan ilk hücre olduğu için seçildi; bu, kuralın maliyet kaynaklı eşitlik bozmasıdır.
  - Aktarım yeniden sınaması, makro F1: ortalama 34,24, çoğunluk 34,31, ağırlıklı 35,52. Ağırlıklı oy 1 puan kuralını geçti.
  - Kötüleşme kontrolü ortalama olasılıkla temiz. Ağırlıklı oyla karşılaştırma, sıfır örnekli modelin bina tahminleri kaydedilince (arka plan notebook'u) yapılacak.
- **Arka plan kararı verildi (7 Kasım, Emirhan onayladı): kayba dahil (varsayılan) kalır.**
  - 3. turda ağırlıklı oyla yıkılmış recall, 3 tohum ortalaması: dahil %13,41 (18,93 / 17,75 / 3,55), yok say %10,65 (12,43 / 17,75 / 1,78).
  - Karo bootstrap'ı (5.000; yok say − dahil): −3,18 puan, %95 aralık [−8,46; −0,69].
  - Yardımcı ölçütler aynı yönde: yıkılmış AUC 0,64 / 0,60, sabit oranda recall %26,43 / %23,27, piksel mIoU 41,26 / 20,20.
  - Kötüleşme kontrolü ağırlıklı oyla iki seçenekte de temiz (eğitilmemiş model: recall 0, makro F1 30,95).
- **Kayıp ağırlığı kararı verildi (8 Kasım, Emirhan onayladı): ağırlıksız (varsayılan) kalır.**
  - 3. turda ağırlıklı oyla yıkılmış recall, 3 tohum ortalaması: ağırlıksız %13,41, ağırlıklı %13,21 (20,71 / 14,79 / 4,14).
  - Karo bootstrap'ı (ağırlıklı − ağırlıksız): −0,36 puan, %95 aralık [−5,16; 3,77].
  - Yardımcı ölçütler: AUC 0,639 / 0,635, sabit oranda recall %26,43 / %29,19, makro F1 35,52 / 36,01, mIoU 41,26 / 41,88. Kötüleşme kontrolü temiz.
  - Tanı ağırlıklı koşularda (arka plan dahil) da aynı: makro F1 etiketli 86,04, açılmamış 61,18, test 36,01.
- **Öğrenme oranı kararı verildi (9 Kasım, Emirhan onayladı): 1e-5.**
  - 3. turda ağırlıklı oyla yıkılmış recall, 3 tohum ortalaması: 1e-4 %13,41 (18,93 / 17,75 / 3,55), 1e-5 %16,17 (20,71 / 17,75 / 10,06). Fark 2,76 puan, kuralın eşiği 2 puan.
  - Karo bootstrap'ı (1e-5 − 1e-4): 2,16 puan, %95 aralık [−6,19; 7,97]. Fark gürültü içinde ve büyük kısmı s2'den geliyor; kural sonuçlardan önce yazıldığı için karar kuralındır.
  - Yardımcı ölçütler aynı yönde: AUC 0,639 / 0,663, sabit oranda recall %26,43 / %27,61, makro F1 35,52 / 36,72, piksel mIoU 41,26 / 42,03 (üç turda da 1e-5 yüksek). Kötüleşme kontrolü temiz.
  - Tanı: ezber azaldı, bölge farkı sürüyor. Makro F1 etiketli 67,82, açılmamış 57,02, test 36,72 (farklar 10,80 ve 20,30). Açılmamış binalarda `noto_0202` dışındaki bloklarda yıkılmış recall %13,69. Izgara koşuları etiketli binaların tahminlerini kaydetmediği için 1e-4 tarafında birebir eş yok; tek ayarı farklı iki koşu benzer farkları veriyor: yok say 26,28 / 28,28, kayıp ağırlıklı 24,85 / 25,18.
  - Noto'daki ayar kararları tamamlandı: E = 2, ρ = 0,5, aktarım ağırlıklı oy, arka plan kayba dahil, kayıp ağırlıksız, öğrenme oranı 1e-5. Koddaki varsayılan 1e-4 kalır (eski koşuların ayar özetleri değişmesin diye); Türkiye koşularında `lr=1e-5` açıkça yazılır.
- **Genelleme tanısının sonucu (7 Kasım; yok say koşuları, 3. tur, 3 tohum, ağırlıklı oy):** Makro F1 etiketli 88,63, açılmamış 62,36, test 34,08. Ezber (26,28 puan) ve bölge farkı (28,28 puan) ikisi de var. Öğrenme oranı denemesinin koşulu sağlandı; kayıp ağırlığı kararından sonra yapılır.
- **Arka plan ve kayıp ağırlığı karşılaştırması (7 Kasım; sonuçlar görülmeden yazıldı):** Her iki kolun skoru `aggregation_table`'daki ağırlıklı oy recall'ıdır (`noto.decision_frame`). Varsayılan kolun koşuları ızgaradan gelir; aynı tohumlarla aynı etiketli kümeleri kullandıkları için karşılaştırma eşlidir.
- **Genelleme tanısının yorumu (7 Kasım; sonuçlar görülmeden yazıldı):** s2'de etiketli binalarda makro F1 %76–99, testte %31–38 çıktı; underfitting yok. Nedeni ayırmak için arka plan koşularında etiketli karolardaki hiç açılmamış binalar ayrı ölçülür. 3. turda, 3 tohum ortalaması, ağırlıklı oyla:
  - Etiketli − açılmamış makro F1 farkı en az 10 puansa **ezber** var sayılır.
  - Açılmamış − test makro F1 farkı en az 10 puansa **bölge farkı** var sayılır. İkisi birlikte görülebilir.
- **Öğrenme oranı, altıncı ayar (Emirhan onayladı, 7 Kasım; sonuçlar görülmeden yazıldı):** Yukarıdaki tanı ezber gösterirse, arka plan ve kayıp ağırlığı kararlarından sonra denenir. Adaylar 1e-4 (varsayılan, BRIGHT) ve 1e-5; seçilen E, ρ, arka plan ve kayıp ağırlığı değişmez; 3 tohum. Ölçüt aynı: 3. turdaki yıkılmış recall'ın 3 tohum ortalaması, ağırlıklı oyla; fark 2 puandan azsa varsayılan kalır. Kötüleşme kontrolü de yapılır. Karar Noto'da verilir, Türkiye etiketleri girmez. Başvuru formu beş ayar saydığı için bu ek, sonuç raporunda ayrıca belirtilir.
- **Yardımcı sıralama ölçütleri (Emirhan onayladı, 7 Kasım; arka plan sonuçları görülmeden yazıldı):** Birincil ölçüt ve bütün karar kuralları değişmez; bu ölçütler hiçbir kararı değiştirmez, birincil ölçütle yan yana raporlanır.
  - **Yıkılmış AUC:** Binalar ortalama yıkılmış olasılığına (`p_destroyed`) göre sıralanır; yıkılmış binalar diğer iki sınıfa karşı ölçülür.
  - **Sabit oranda recall:** Test binalarının, havuzdaki gerçek yıkılmış payı kadarı (Noto: 558 / 4.132 = %13,5) `p_destroyed` sırasına göre işaretlenir; bulunan yıkılmışların oranı verilir. Oran bütün kollarda aynıdır ve testten alınmaz. Bu bir raporlama ölçütüdür, harita üretme kuralı değildir.
  - **Neden:** Izgara tahminlerinde (7 Kasım) seçilen ayarın tohumlar arası recall farkı 15,38 puanken sabit oranda recall farkı 3,55 puan. Tohum gürültüsünün büyük kısmı karar eşiğinden geliyor.
  - **Şeffaflık:** Izgara kuralı sabit oranda recall ile işletilseydi (2; 0) seçilirdi (ortalamalar: (2; 0) 27,81, (2; 0,5) 26,43, (5; 0) 28,99, (5; 0,5) 25,44, (10; 0) 27,22, (10; 0,5) 26,43). Kural sonuçlardan önce yazıldığı ve fark gürültü içinde kaldığı için karar değişmez.
- **Donmuş özellik testi (Emirhan onayladı, 7 Kasım; sonuçlar görülmeden yazıldı):** Sorunun tam ağ eğitiminde mi, özelliklerde mi olduğunu ayırır.
  - **Model:** Noto'yu görmemiş hazır DamageFormer; hiç eğitilmez. Özellik, k-merkez ile aynı kod: `fusion_layer_3`, bina alanı ağırlıklı ortalama, L2 normalize.
  - **Sınıflandırıcı:** Etiketli küme üzerinde standartlaştırma ve çok sınıflı lojistik regresyon; C = 1, sınıf ağırlığı dengeli, ayar yapılmaz. Etiketli kümeler ızgaranın rastgele kolundakilerle aynıdır (aynı tohumlar; 847, 1.693, 2.540 bina).
  - **Karar:** 3. turda (N_L = 2.540), 3 tohum ortalaması, Noto testinde yıkılmış AUC. Eşik 0,70 (18 ızgara koşusunun en iyisi 0,685; seçilen ayarın ortalaması 0,64).
    - **≥ 0,70:** Özellikler ayırıyor, sorun tam ağ eğitiminde. Sıradaki deney yalnız başlık ya da sınırlı katman eğitimi olur (ayrı onay).
    - **< 0,70:** Özelliklerin ya da SAR sinyalinin sınırı muhtemel; yeni eğitim rejimi denemek için gerekçe zayıflar.
  - C = 0,01; 0,1; 10 yalnız duyarlılık için raporlanır, kararı değiştirmez. Öğrenme oranı kuralı değişmez. Türkiye etiketleri girmez.
  - **Sonuç (8 Kasım): özellikler ayırmıyor.**
    - 3. tur, C = 1, 3 tohum ortalaması yıkılmış AUC 0,587 (0,588 / 0,606 / 0,566); eşik 0,70. Karıştırılmış etiket kontrolü 0,478.
    - Duyarlılık: C = 0,01 / 0,1 / 10 için 0,605 / 0,593 / 0,584.
    - Aynı tohumlarda tam ince ayar (0,673 / 0,660 / 0,583) her tohumda daha iyi.
    - Yalnız başlık, sınırlı katman ya da LoRA gibi yeni bir eğitim rejimi denenmez.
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
- **Üst sınır:** Bütün havuzla ince ayar: 3 epoch (254.004 örnek), 3 tohum. Aynı eğitim ayarları (Bölüm 2, P1'de seçilen kayıp dahil), aynı kırpıntı kuralı. Üst sınır, 3. epoch sonundaki modeldir. Her epoch sonundaki test sonucu yalnız kayıt için tutulur, seçim için kullanılmaz. Neden 3 epoch (P0 kararı, 4 Kasım): tek epoch'ta her bina bir kez görülüyor; üst sınırın az eğitilmiş kalma riski var.
  - **Uygulama (9 Kasım, Emirhan onayladı; `src/bright_al/upper_bound.py`):** Bir epoch N_P = 84.668 örnektir ve aktif öğrenme turlarındaki gibi örneklerin yarısı kaynak karolardan gelir (ρ = 0,5); toplam 254.004 örnek. Bu, E'nin turlardaki tanımıyla aynıdır. Diğer ayarlar Noto'da dondurulanlardır (Bölüm 4). Her epoch bir öncekinden devam eder; her epoch sonunda test ve eğitim kümesi ölçülür (yalnız kayıt). Son modelin ağırlıkları RQ3 (K1, K4) ve harita için saklanır. Bir tohum yaklaşık 20 saat sürdüğü için koşu oturumlara bölünür (`notebooks/p1_upper_bound_{1,2,3}.ipynb`): her oturum bir öncekinin çıktısıyla ve 1. oturumun kod sürümüyle devam eder; farklı ayarla ya da kodla devam reddedilir. Alt sınır (sıfır örnekli model) aynı notebook'ta ağırlıklı oyla ölçülür.
  - **Epoch sayısı yeniden tartışıldı (9 Kasım), 3 kalır:** Öğrenme oranı 1e-5'e düştüğü için daha uzun eğitim düşünüldü. Türkiye'de doğrulama kümesi olmadığı için daha uzun eğitimin daha iyi olacağı bilinemez; Noto'daki ezber ve bölge farkı fazla eğitimin testte kötüleştirebileceğini gösteriyor. Epoch başına eğitim kaybı ve test sonucu raporlanır.
- **Blok bootstrap (ROADMAP Bölüm 6):**
  - 10.000 yeniden örnekleme, sabit bootstrap tohumu 0.
  - Yıkılmış recall için örneklenen birim, yıkılmış içeren 23 test bloğudur. Yıkılmış içermeyen bloklar bu ölçüte katkı vermez (F1'deki yeterlilik kuralıyla aynı). Diğer ölçütlerde 34 bloğun hepsi örneklenir.
  - Her örneklemede her kol ve tohum için recall, havuzlanmış sayımlardan hesaplanır: yıkılmış doğru sayısı / yıkılmış sayısı. Δ, tohum ortalamalı (strateji − rastgele) farktır.
  - Bonferroni: iki strateji rastgeleyle karşılaştırıldığı için iki yönlü %97,5 güven aralığı alınır. Alt sınır, örneklem dağılımının 1,25'inci yüzdeliğidir.
  - Karar kuralı ROADMAP Bölüm 6'daki gibidir: (a) güven aralığının alt sınırı sıfırın üstünde ve (b) Δ bütün tohumlarda pozitif.
  - **(c) Asgari kesinlik koşulu (danışman revizyonu, Emirhan onayladı, 9 Kasım; ana deney başlamadan, sonuç görülmeden):** %5 bütçede stratejinin yıkılmış kesinliği (precision), tohum ortalamasıyla, rastgele kolunkinden en fazla 3 puan düşük olmalı. Kesinlik her tohumda tam test kümesinin havuzlanmış sayımlarından hesaplanır (doğru "yıkılmış" / "yıkılmış" denen bina). H1 üç koşul birlikte sağlanırsa desteklenir. Gerekçe: duyarlılık artışının yanlış alarm pahasına elde edilmesini dışlamak. Yıkılmış kesinliği ve F1 birincil sonucun yanında, makro F1 tamamlayıcı ölçüt olarak raporlanır; yıkılmış F1 ve makro F1 için de aynı bootstrap'la (34 blok) güven aralığı verilir. Kod (28 Kasım, testlendi): `stats.precision_check` koşul (c); `stats.h1` üç koşulu birlikte döndürür, yalnız (a) ve (b) `stats.h1_recall`'dadır. Tam 3 puan düşüklük koşulu sağlar; bir tohumda hiç "yıkılmış" denmemişse kesinlik tanımsızdır ve koşul sağlanmaz.
- **Tekrar sayısının 5'e çıkarılması (genişletme G1, ROADMAP'te "tohum 4 ve 5"; 28 Aralık 2026, tohum 3 ve 4 koşulmadan yazıldı):**
  - Tohum 3 ve 4, tohum 1–2'nin koştuğu kod sürümüyle (`dfb7916`) ve aynı ayarlarla koşulur (`notebooks/p3_core_s34_1.ipynb`; sorgu tohumu s, eğitim tohumu 100 + s).
  - Birincil sonuç, 3 tohumla verilen H1 kararıdır (9 Aralık); o karar değişmez.
  - 5 tohumla aynı kural (a)–(c), aynı birimler (23 blok; duyarlılık analizi için 2 × 2 üst bloklar), aynı bootstrap (10.000 çekim, tohum 0) ve Bonferroni %97,5 aralıkla yeniden uygulanır ve ek sonuç olarak raporlanır. 5 tohumda bir koşul sağlanmazsa bu, H1'in sağlamlığına ilişkin bir sınırlılık olarak yazılır.
  - Yan ölçütler (kesinlik, F1, AUC, AP, AULC) ve kolların tohumlar arası yayılımı 5 tohumla da raporlanır.
- **2 × 2 blok duyarlılık analizi:**
  - Üst blok = `şehir_(BX // 2)(BY // 2)`. Blok kimliği `şehir_BXBY` biçiminde olduğu için birleştirme ızgaraya oturur (her üst blok yaklaşık 2 km).
  - 27 test üst bloğu çıkıyor; 18'inde yıkılmış var (en az 15 koşulu yine sağlanıyor). Testteki yıkılmışların en fazla %22'si tek bir üst blokta.
  - Bootstrap bu birimlerle tekrarlanır ve birincil sonuçla yan yana verilir.
  - Karar 3 × 3 bloklarla verilir; bu önceden belirlendi. 2 × 2'de koşul (a) sağlanmıyorsa bu sınırlılık olarak yazılır ve iddia buna göre daraltılır.
- **Mekânsal bağımlılık analizi (danışman revizyonu, Emirhan onayladı, 9 Kasım; sonuç görülmeden):** Test binaları, aynı yerleşimdeki en yakın aday havuzu binasına uzaklıklarına (merkezden merkeze) göre üç gruba ayrılır: 100–200 m (6.911 bina), 200–400 m (12.220), 400 m ve üstü (7.195). Gruplar yalnız bina konumlarından, etiketlere bakılmadan belirlendi (en kısa uzaklık 101 m, ortanca 293 m). Yıkılmış recall ve Δ her grupta ayrıca raporlanır; karar kuralı uygulanmaz. Yalnız 200 m'den ve 400 m'den uzak binalarla hesaplanan sonuçlar, tamponu yeniden eğitim yapmadan genişletmenin etkisine yaklaşır. Farklı tamponla yeniden bölme yapılmaz: bölme sonuçlardan önce sabitlendi. Kod (28 Kasım, testlendi): `src/bright_al/distance.py`, `scripts/make_distance_bands.py`; bantlar `[100, 200)`, `[200, 400)`, `[400, ∞)` m. Betik yukarıdaki üç sayıyı birebir üretmeden dosya yazmaz; bant ataması `splits/test_distance_bands.csv`'de sabit.
- **Komşuluk analizi (keşif amaçlı; Guo vd. 2026, arXiv 2610.38162, Bölüm 4.2 ve Tablo 3'ten uyarlandı; 28 Kasım, sonuçlara bakılmadan tanımlandı):** Modelin binanın kendisine mi, komşularının hasarına mı baktığını sınar. Karar kuralı uygulanmaz.
  - **Komşular:** Test binasının merkezine en fazla 30 m uzaklıkta (merkezden merkeze, EPSG:32637) merkezi bulunan diğer bütün etiketli Türkiye binaları. Bölmeye bakılmaz (havuz, test, tampon ve piksel almayan binalar dahil), karo sınırları aşılabilir. Guo vd. 0,5 m'lik görüntüde 64 piksel (yaklaşık 30 m) kullanıyor; aynı fiziksel yarıçap alındı.
  - **Hasarlı:** Hasarlı ya da yıkılmış (etiket 2 veya 3).
  - **Katmanlar (bu sırayla atanır, birbirini dışlar):** komşusuz (30 m içinde bina yok); uyumlu (komşuların en az %75'i binayla aynı düzeyde); yalnız hasarlı (bina hasarlı, komşuların %25'inden azı hasarlı); yalnız sağlam (bina sağlam, komşuların en az %75'i hasarlı); düzey uyumsuz (bina hasarlı, komşuların en az %25'i hasarlı ama %25'inden azı binayla aynı düzeyde); karışık (hiçbiri).
  - **Raporlanan:** Her katmanda bina sayısı, yıkılmış binalarda yıkılmış recall (tohumlar havuzlanır), sağlam binalara "yıkılmış" denme oranı; şehir başına katman payları. Önce alt ve üst sınır modelleri, P3'te her kol. 30'dan az yıkılmış binası olan katmanlarda recall yalnız sayıyla verilir.
  - **Beklentiler (Guo vd.'ye göre):** Yalnız kalmış yıkılmış binaların recall'ı uyumlu yıkılmışlardan düşük; yalnız sağlam binalara "yıkılmış" denme oranı uyumlu sağlamlardan yüksek. Antakya'daki yanlış pozitifler ve İslahiye'deki düşük recall bu katmanlarda toplanıyorsa komşuluk açıklaması desteklenir.
  - **Duyarlılık:** Aynı analiz 50 m yarıçapla bir kez tekrarlanır.
  - Kod: `src/bright_al/neighbourhood.py`, testleri `tests/test_neighbourhood.py`; analiz `scripts/neighbourhood_analysis.py`.
- **Eşikten bağımsız yan ölçütler (1 Aralık, Emirhan onayladı; tohum 1 ve 2'nin sonuçları görülmeden eklendi):** Her kol ve tohum için test binalarında yıkılmış AUC ve ortalama kesinlik (AP); puan, bina içi ortalama yıkılmış olasılığıdır. Strateji − rastgele farkı tohum başına ve ortalama olarak verilir. Karar kuralına girmez. Amaç: recall artışının yalnız karar eşiğinin kaymasından ("daha çok yıkılmış demek") gelip gelmediğini görmek; recall ile birlikte AUC ve AP de artıyorsa kazanç sıralamadan da gelir. Ayrıca her kolun etiketli kümesindeki yıkılmış bina sayısı recall'ın yanında raporlanır (kazancın yalnız sınıf dengesinden gelip gelmediği sorusu için betimleyici). Kod: `stats.auc`, `stats.average_precision` (scikit-learn ile karşılaştırmalı test), `scripts/p3_decision.py`.
- **Sınıf bileşimi kontrolü (9 Aralık, Emirhan onayladı; eşlenmiş kollar koşulmadan, sonuçları görülmeden tanımlandı):** Soru: entropi ve k-center'ın rastgele seçime üstünlüğü, etiketli kümeye daha çok yıkılmış ve hasarlı bina getirmesinden mi, yoksa aynı sınıf içinde daha yararlı binaları seçmesinden mi geliyor? En yakın emsal, alt örneklemeyi aktif öğrenmenin ulaştığı sınıf oranına eşitleyen karşılaştırmadır (Ertekin vd., 2007, doi:10.1145/1321440.1321461). Uzaktan algılamada rastgele kolun zayıflığı, nadir sınıfı az toplamasına bağlanmıştır (Růžička vd., 2020, arXiv 2008.11201).
  - **Kollar:** Her tohum s ∈ {0, 1, 2} ve her strateji A ∈ {entropi, k-center} için bir eşlenmiş rastgele kol R(A). R(A) her turda, A'nın o turda sorguladığı binalardaki hasarsız, hasarlı ve yıkılmış sayıları kadar binayı, kendi etiketsiz havuzunun aynı sınıfından, yerine koymadan ve düzgün dağılımla seçer. Böylece her turda R(A)'nın etiketli kümesinin sınıf sayıları A'nınkiyle birebir aynıdır ve kümeler turlar boyunca iç içe kalır. R(A) gerçek etiketleri kullandığı için sahada uygulanabilir bir yöntem değil, yalnız kontroldür.
  - **Sabit tutulanlar:** Tur-0 kümesi ve tur-0 modeli (P3 çekirdeğinin ortak tur-0 checkpoint'i yeniden kullanılır; bulunamazsa aynı tohumlarla yeniden eğitilir ve bu raporlanır), bütçeler, S(N_L), eğitim tohumu, donmuş ayarlar (Bölüm 4) ve her turun bir önceki turun modelinden devam etmesi. Sınıf içi seçim, tohum s ve tur r'den türetilen sorgu tohumuyla yapılır. A yeniden koşulmaz: A'nın tur tur sorguları P3 çekirdeğinin kaydedilmiş seçim dosyalarından (`labelled_r{r}.npy`) okunur, A'nın sonuçları P3 çekirdeğininkilerdir.
  - **Ayrıştırma:** Δ_seçim = A − R(A), aynı sınıf bileşiminde sınıf içi seçimin etkisidir. Δ_bileşim = R(A) − rastgele, sınıf bileşiminin etkisidir. İkisinin toplamı H1'deki Δ'ya eşittir.
  - **Karar kuralı (yalnız Δ_seçim için; H1'in kararını değiştirmez):** H1'deki düzen aynen kullanılır: %5 bütçede yıkılmış recall, tohum ortalaması, yıkılmış içeren 23 test bloğu üzerinde 10.000 yeniden örnekleme (bootstrap tohumu 0), iki strateji için Bonferroni'li iki yönlü %97,5 aralık. (a) Aralığın alt sınırı sıfırın üstünde ve (b) Δ_seçim üç tohumda da pozitifse sonuç "kazanç yalnız sınıf bileşiminden gelmiyor" olarak yazılır. Aralık sıfırı içeriyorsa "bu düzende kazanç sınıf bileşimiyle açıklanabiliyor; sınıf içi seçimin etkisi gösterilemedi" yazılır; etkinin yokluğu iddia edilmez. Aralığın üst sınırı sıfırın altındaysa "sınıf içi seçim rastgele seçimden kötü" yazılır.
  - **Raporlananlar (karar kuralına girmez):** Δ_bileşim ve aralığı; yıkılmış kesinlik, F1, AUC ve AP farkları; tur tur eğriler ve AULC; 2 × 2 üst blok duyarlılığı; her kolun etiketli kümesindeki sınıf sayıları (eşitlik kodla kontrol edilir) ve farklı karo sayısı. Eşlenmiş kol etiketleri daha çok karoya yayabilir; bu fark sınırlılık olarak yazılır.
  - **Maliyet:** 2 kol × 3 tohum × 4 tur. P3 çekirdeğinde rastgele kolun 4 turu (eğitim, değerlendirme dahil) tohum başına yaklaşık 2,4 saat sürdü; toplam yaklaşık 14,4 T4 saati, iki GPU'da tek oturum.
  - **Kod (9 Aralık, eşlenmiş kolların sonuçlarından önce gönderildi):** Seçim `selection.select_matched`, döngü `al_loop._matched_query`, notebook `notebooks/p3_matched_1.ipynb`. Karar `scripts/p3_matched_decision.py`: önce tur 0'ın aynılığını, 24 eşlenmiş turun hepsinde sınıf sayılarını ve donmuş ayarları kontrol eder. Eşlenmiş kolların entropi ve k-center'ın kopyası olduğu sahte bir koşuyla sınandı: Δ_seçim tam 0, Δ_bileşim H1'deki farkı birebir verdi (+14,8 [+8,1; +18,6] ve +14,1 [+4,3; +23,2]).
- **Tahmine göre tabakalı rastgele kol (11 Aralık, Emirhan onayladı; kod yazılmadan ve kol koşulmadan tanımlandı):** Sınıf bileşimi kontrolü, aktif öğrenmenin rastgeleye karşı kazancının etiketli kümenin sınıf bileşiminden geldiğini, entropinin sınıf içindeki seçiminin ise sıralamayı iyileştirmeyip modeli temkinli yaptığını gösterdi. Soru: gerçek etiketleri kullanmadan, modelin hasar dediği binalardan rastgele seçerek aynı bileşim kazancı elde edilebilir mi?
  - **Kol (`stratified`):** Her tur r ≥ 1'de bir önceki turun modeliyle havuz geçişi yapılır (entropi kolundaki gibi, fp16). Her etiketsiz havuz binasına testteki kuralla bina tahmini verilir (ağırlıklı oy, Bölüm 4). İki tabaka: H = "hasarlı" ya da "yıkılmış" denen binalar, L = "hasarsız" denenler. Sorgunun ⌈q/2⌉ kadarı H'den (H küçükse tamamı), kalanı L'den, tabaka içinde yerine koymadan ve düzgün dağılımla seçilir. Yarı payı, hibrit kol ve sayım analizindeki ikinci tasarımla aynıdır; sonuçlara göre ayarlanmaz. Gerçek etiket kullanılmaz.
  - **Sabit tutulanlar:** P3 çekirdeğinin ortak tur 0'ı (küme ve checkpoint kopyalanır), bütçeler, S(N_L), eğitim tohumu, donmuş ayarlar; tohumlar 0, 1, 2. Rastgele, entropi ve k-center kolları yeniden koşulmaz; sonuçları P3 çekirdeğinden gelir.
  - **Birincil ölçüt bu kol için %5'te yıkılmış F1'dir (recall değil).** Gerekçe: sınıf bileşimi kontrolünde argmax'taki yıkılmış recall'ın eğitim kümesinin sınıf oranına çok duyarlı olduğu görüldü (eşlenmiş kollar recall'da üst sınırı geçip kesinliği yarıya indirdi). F1 recall ile kesinliği birlikte ölçer. Bu seçim bu kolun sonuçları görülmeden yapıldı.
  - **Karar kuralı (D = tabakalı − A, A ∈ {entropi, k-center}):** Yıkılmış F1 her tohumda tam test kümesinin havuzlanmış sayımlarından hesaplanır; D tohum ortalamasıdır. 34 test bloğu üzerinde 10.000 yeniden örnekleme (bootstrap tohumu 0), iki karşılaştırma için Bonferroni'li iki yönlü %97,5 aralık. (i) Alt sınır > 0 ve D üç tohumda da > 0 ise "tabakalı daha iyi"; (ii) alt sınır > −3 puan (F1'de 0,03) ve D üç tohumda da > −3 puan ise "tabakalı, A'dan kötü değil" (marj H3'teki 3 puandır); (iii) üst sınır < 0 ise "tabakalı daha kötü"; (iv) hiçbiri değilse "ayırt edilemedi". Koşullar bu sırayla denenir, ilk tutan sonuç yazılır.
  - **Raporlananlar (karar kuralına girmez):** tabakalı − rastgele farkı (yıkılmış F1 ve recall, aynı aralıkla); yıkılmış recall, kesinlik, AUC, AP, makro F1, AULC; her stratejinin kendi "yıkılmış" çağrı sayısında (en yüksek puanlı k bina) recall; etiketli kümenin sınıf sayıları; tur başına H tabakasının büyüklüğü, sorgunun H'den gelen kısmı ve H'den gelen binaların sınıf dağılımı; etiketli karo sayısı.
  - **Not:** Tabaka içinde rastgele seçildiği için bu kolun etiketleri, her turda bilinen seçim olasılıklarıyla alınmış bir örneklemdir; entropi ve k-center etiketleri değildir. Bu, ileride sayım analizinde kullanılabilir; bu deneyin kararına girmez.
  - **Maliyet:** Tohum başına entropi kolu kadar (yaklaşık 2,6 saat; havuz geçişi dahil), 3 tohum yaklaşık 7,8 T4 saati.
- **Sayım analizi (keşif amaçlı; 1 Aralık, Emirhan onayladı; sonuçlara bakılmadan tanımlandı):** Soru: kusurlu bir modelin tahminleri ve uzmanın denetlediği küçük, rastgele bir bina örneklemiyle, test alanındaki yıkılmış bina sayısı ne kadar doğru ve hangi güven aralığıyla tahmin edilebilir? Karar kuralı uygulanmaz; H1'i ve eğitimi etkilemez.
  - **Hedef:** Test alanındaki 26.326 binanın (BRIGHT bina sınırları; listede olmayan binalar kapsam dışı) yıkılmış bina sayısı T = 450. İkincil olarak yerleşim başına T.
  - **Modeller (tahminler f):** Sıfır örnekli model; üst sınır; üç kolun %5 modelleri. Tekrarı olan her model için her tohum ayrı hesaplanır, sonuçlar tohum ortalamasıyla verilir. Birincil f, bina tahmininin "yıkılmış" olması (0/1, haritalardaki tahmin); ikincil f, bina içi ortalama yıkılmış olasılığı.
  - **Denetim tasarımları (benzetim; test etiketleri uzman denetimi yerine kullanılır):** (D1) yerine koymadan basit rastgele örneklem, n ∈ {100, 250, 500, 1.000}; (D2) modelin tahminine göre iki tabaka ("yıkılmış" denen / diğerleri), örneklemin yarısı birinci tabakadan (tabaka küçükse tamamı), kalanı ikinciden.
  - **Kestiriciler:** (E0) modelin ham sayımı Σf (denetimsiz); (E1) yalnız denetim etiketleri (Horvitz–Thompson; tabakalı tasarımda tabaka ağırlıklarıyla); (E2) fark kestiricisi: Σf + ağırlıklı (y − f) toplamı (Horvitz ve Thompson, 1952; Angelopoulos vd., 2023). %95 güven aralığı normal yaklaşımla, sonlu evren düzeltmesiyle ve tasarıma uygun varyansla.
  - **Benzetim:** Her model, tasarım ve n için 2.000 denetim çekilir (sabit tohum 0). Raporlanan: yanlılık, RMSE, aralığın T'yi kapsama oranı (%95'e yakın olmalı), ortalama aralık yarı genişliği. Yerleşim başına: aynı tasarımlar yerleşim içinde, n ∈ {100, 250}.
  - **Beklenti:** E1 ve E2 tasarım gereği yansızdır; E0 yanlıdır. Daha iyi model E2'nin aralığını daraltır. Seyrek olay ve küçük n'de normal yaklaşım kapsamı düşürebilir; kapsama oranı bu yüzden raporlanır, gizlenmez.
  - **Sınır:** Aktif öğrenmenin seçtiği etiketler (entropi, k-merkez) belirlenimli seçildiği için yansız sayımda kullanılmaz; yalnız rastgele seçilen etiketler (başlangıç kümesi, rastgele kol) olasılık örneklemidir. Bai vd. (2024) aynı soruyu afet bağlamında Neyman dağılımlı tabakalı örneklemeyle ele alıyor; tam metni okunup analizin yorumunda kullanılacak.
- **Hata analizi (keşif amaçlı; 21 Aralık, Emirhan onayladı; örneklem çekilmeden ve hiçbir bina görüntüsüne bakılmadan tanımlandı):** Soru: modelin yıkılmış binalardaki hataları hangi bina ve görüntü özellikleriyle birlikte görülüyor? Test sonuçları bilindikten sonra tanımlandı; yalnız tartışmaya girer, hiçbir model ya da ayar seçimine girmez. Karar kuralı uygulanmaz.
  - **Otomatik kısım (bütün test binaları):** Üst sınır (3. epoch) ve üç ana kolun %5 modelleri, 3 tohum ortalaması. Raporlanan: yıkılmış binaların tahmin dağılımı (hasarsız / hasarlı / yıkılmış); yıkılmış recall'un bina alanı çeyreğine (bütün test binalarının çeyrekleri, etiketsiz; H1 betiğindeki gibi), karo kenarına değmeye (ayak izi kenara 1 pikselden yakın, `scripts/count_labels.py`) ve yerleşime göre dağılımı; yanlış alarmların gerçek sınıfı ve yerleşimi; üst sınırın tutarlı olarak kaçırdığı yıkılmışların kaçını her kolun bütün tohumlarda kaçırdığı.
  - **Gruplar (elle kısım):** Üst sınırın 3. epoch tahminleri (ağırlıklı oy); bir bina, üç tohum aynı sonucu veriyorsa gruba girer. KY: gerçek yıkılmış, hiçbir tohum "yıkılmış" demiyor (266 bina). BY: gerçek yıkılmış, üç tohum da "yıkılmış" diyor (110). YA: gerçek hasarsız ya da hasarlı, üç tohum da "yıkılmış" diyor (95). DY: gerçek hasarsız ya da hasarlı, hiçbir tohum "yıkılmış" demiyor.
  - **Örneklem:** `numpy.random.default_rng(0)`, sırayla: KY'den 40, BY'den 40, YA'dan 40 bina, yerine koymadan, düzgün. Her seçilen YA binası için DY'den bir eş: aynı karodan ve aynı gerçek sınıftan; yoksa aynı karodan herhangi bir DY binası; o da yoksa aynı yerleşimden ve aynı gerçek sınıftan (adaylar arasından düzgün, daha önce seçilmemiş). Toplam 160 bina karışık sırayla gösterilir. İlk 80 sıradaki binalardan 10'u, son 80 sıranın arasına rastgele yerlere ikinci kez konur (toplam 170 gösterim); yeniden işaretleme tutarlılığı bunlardan ölçülür. Örneklem bu tanım gönderildikten sonra çekilir.
  - **Görüntüler:** Gereken 88 test karosunun olay öncesi optik ve olay sonrası SAR görüntüsü HF aynasından, Zenodo v2.4 arşiviyle boyut ve CRC32 eşleşmesi doğrulanarak indirilir. Her bina için ayak izinin çevreleyen kutusunun merkezinde kare kesit; kenar max(200 piksel ≈ 70 m, kutunun uzun kenarının 3 katı), karo dışı siyah. SAR gri tonlu, karonun 2.–98. yüzdeliklerine göre gerilir. Ayak izi gizlenebilen ince bir çizgiyle üstte gösterilir.
  - **Gösterilen / gizlenen:** Gösterilen: iki kesit, gerçek etiket, yerleşim, bina alanı. Gizlenen: grup, modelin tahmini ve olasılıkları.
  - **Sorular (her biri Evet / Hayır / Emin değilim; isteğe bağlı not):** S1 Ayak izi optik görüntüde binanın üstüne oturuyor mu? S2 Bina SAR görüntüsünde seçilebiliyor mu? S3 Komşu bir binanın SAR'daki yanaşması (layover) ya da gölgesi binanın üstüne düşüyor mu? S4 Bina başka binalara bitişik mi? S5 Etiket görüntülerle uyumlu görünüyor mu?
  - **Analiz:** Her soru için "Emin değilim" dışındaki cevaplarda S1, S2, S5'te "Hayır", S3, S4'te "Evet" payı; "Emin değilim" payı ayrıca verilir. Karşılaştırmalar KY − BY ve YA − DY; fark için %95 bootstrap aralığı (10.000, tohum 0; KY ve BY grup içinde, YA–DY eşler halinde yeniden örneklenir). Grup başına 40 binayla yalnız büyük farklar (yaklaşık 30 puan) ayırt edilebilir. Tekrar gösterilen 10 binada soru başına aynı cevap oranı. Her örneklem binası için otomatik olarak (gösterilmeden) alan, karo kenarı ve üç kolun %5 modellerinin tahmini de kaydedilir.
  - **Sınır:** Tek ve uzman olmayan bir değerlendirici (Emirhan); değerlendiriciler arası uyum ölçülemez. Olay sonrası optik görüntü yok; yıkım yalnız SAR'dan ve etiketten görülür. Sayfa yalnız Emirhan'a açık kalır (optik CC BY-NC 4.0).
  - **Değişiklik (22 Aralık, 1 gösterim işaretlendikten sonra, Emirhan onayladı):** Emirhan tek SAR görüntüsünde her binanın yıkık göründüğünü, hiçbir şeyin net olmadığını bildirdi. İşaretlemeye devam etmeden: (1) **Örnek kartı:** Havuz karolarından (test dışı) 4 karo, her birinden etiketi hasarsız ve yıkılmış birer bina; aynı kesit kuralıyla gösterilir. Seçim: alanı test binalarının en büyük çeyreğinde (≥ test alanlarının 75. yüzdeliği) olan, karo kenarına değmeyen, tampon ve sıfır piksel listelerinde olmayan havuz binaları; iki sınıftan da en az bir aday içeren karolar `default_rng(0)` ile karıştırılır, sırayla gezilir, yerleşimi daha önce seçilmiş karo atlanır, her karoda iki sınıftan birer bina düzgün seçilir. (2) **Benek yumuşatma:** SAR kesitinin, gerilmiş karoya uygulanmış 5×5 medyan süzgeçli hali; sayfa yumuşatılmış hali varsayılan olarak gösterir, ham hale geçilebilir. (3) **S2 yeni metni:** "Ayak izinin üstünde ya da hemen yanında, SAR'da düzenli parlak çizgi ya da köşe görüyor musun?" (yorum değil, görüleni soruyor). SAR'dan karar verilemeyen her soruda "Emin değilim" kullanılır. İlk gösterimin (b001) S2, S3 ve S5 cevapları silinir, yeniden cevaplanır.
  - **Değişiklik 2 (22 Aralık, 3 gösterim işaretlendikten sonra, Emirhan bildirdi):** Kesitlerin yarısından çoğunda (160'ın 94'ü) pencere karonun dışına taşıyor ve o kısım siyah kalıyordu. Kesit artık aynı boyutta kalıp karonun içine kaydırılır (kenara yakın bina ortada değil kenarda durur; modelin gördüğü de bu karodur). Ayak izi karo kenarına değen 54 örneklem binasında sayfada "bina karonun kenarında" notu gösterilir. Örnek kartı da aynı kuralla yeniden üretilir. Kaydırmadan sonra 4 kesitte (b022, b087, b133, b145) optiğin %34–75'i verinin kendisinde boş (görüntü kapsamı dışında); bunlar olduğu gibi gösterilir.
  - **Değişiklik 3 (22 Aralık, 3 gösterim işaretlendikten sonra, Emirhan onayladı):** Emirhan tek SAR görüntüsünden yıkımın okunamadığını, olay sonrası optikle anlayabileceğini bildirdi. (1) **Olay sonrası optik:** Maxar Open Data `Kahramanmaras-turkey-earthquake-23` koleksiyonu (CC BY-NC 4.0). Her kesit penceresi, BRIGHT karosunun ızgarasına (EPSG:32637, karonun piksel boyu) yeniden örneklenerek okunur. Kaynak, pencereyi en az %95 geçerli (sıfır olmayan) pikselle kaplayan, 6 Şubat 2023 04:17 sonrası çekimlerden en erken tarihlisi; eşitlikte en küçük eğik bakış açısı. Uygun çekim yoksa panel boş kalır ve sayfada belirtilir. Örnek kartına da eklenir. (2) **S5 yeni metni:** "Olay sonrası optiğe göre bina: sağlam / hasarlı / yıkılmış / karar veremiyorum" (Emirhan'ın kendi değerlendirmesi). (3) **Gerçek etiket sayfada artık gösterilmez** (örnek kartında gösterilir), cevap etiketten etkilenmesin diye. Önceki S5 cevapları (b002, b004) silinir. **Analiz eki:** S5 BRIGHT etiketiyle karşılaştırılır; grup başına Emirhan'ın "yıkılmış" deme payı ("karar veremiyorum" dışında), KY − BY ve YA − DY, aynı bootstrap. **Sınır:** Maxar çekimleri eğik açılı olabilir (yüksek bina yatık, ayak izi kayık görünebilir). BRIGHT etiketlerinin hangi görüntüyle üretildiği bilinmiyor; karşılaştırma bağımsız bir doğrulama değil, uzman olmayan bir değerlendiricinin görüşüdür. **Seçim kuralı düzeltmesi (aynı gün, olay sonrası optikle hiçbir cevap verilmeden):** "En erken" kuralı 168 kesitin 162'sinde 30°'den eğik çekim seçti (ortanca 40,4°); yüksek binaların çatısı ayak izinden metrelerce kayık ve görüntü bulanık çıktı. Yeni kural: 14 Şubat 2023 (dahil) ve öncesindeki çekimler arasından eğik bakış açısı en küçük olan, eşitlikte en erken, yine ≥ %95 geçerli piksel; bu tarihe kadar uygun çekim yoksa sonrakilerden aynı kural. Tarih sınırı, sonraki yıkım ve enkaz kaldırmanın görüntüye karışmasını sınırlamak için. Bu bölgelerdeki en dik açılı çekimler bile çoğunlukla 30°'den eğik (14 Şubat'a kadar ortanca 34,1°); sayfada ayak izinin yer seviyesini gösterdiği, ayakta duran binaların çatısının kayık görünebileceği yazılır. **Uygulama notu:** Değişiklik 3 sayfaya konana kadar Emirhan eski sürümle b005–b010'u da işaretledi (etiket görünürken, olay sonrası optik yokken). Eski anlamdaki 8 S5 cevabının hepsi (b002, b004–b010) silindi; bu gösterimlerin S1–S4 cevapları korunur ve analizde bu durum not edilir.
  - **Değişiklik 4 (24 Aralık, Emirhan onayladı; elle inceleme 10 gösterimde durdu, hiçbir analiz yapılmadan):** 170 gösterim × 5 soru Emirhan için fazla, SAR uzman olmayan biri için okunamıyor. Elle inceleme bırakılır; o ana kadar cevaplanan 9 binanın (b001, b002, b004–b010) S1–S4 cevapları analize girmez, sayfada ve `answers` koleksiyonunda silinmeden kalır. Yerine (A) ve (B) gelir.
    - **(A) Otomatik ölçütler.** Kapsam: `tiles.txt`'teki 54 karonun KY/BY/YA/DY gruplarındaki bütün test binaları (grup tanımı yukarıdaki gibi; tohumları ayrışan binalar dışarıda). Ayak izi = binanın pikselleri (merkezi poligonun içinde kalan pikseller, `footprints.rasterize`). **A1 bitişik:** aynı karodaki başka bir binanın pikseli, ayak izine 1 m (karonun piksel boyuyla yuvarlanmış piksel sayısı) mesafe içinde. **A2 komşu sayısı:** Türkiye etiketlerindeki (bütün bölmeler) başka binalardan ağırlık merkezi 30 m içinde olanların sayısı (`turkey_buildings.csv` x, y; komşuluk analizindeki tanım). **SAR ölçütleri** (olay sonrası SAR karosu, ham 8 bit değerler): değeri 0 olan, 4-bağlantılı ve en az 10.000 piksellik bölgeler veri yok sayılır ve dışarıda kalır. Her geçerli piksele karodaki geçerli pikseller içindeki yüzdelik sırası verilir (eşitlerde orta sıra, 0–100). Halka = ayak izine 10 m içindeki, ayak izi dışındaki pikseller. Ayak izinin ya da halkanın geçerli piksel payı %50'nin altındaysa binanın SAR ölçütü yoktur. **A3** ayak izindeki yüzdelik sıraların ortancası; **A4** ayak izinde yüzdelik sırası > 90 olan piksel payı (parlak); **A5** halkada parlak pay; **A6** halkada yüzdelik sırası < 10 olan pay (karanlık, gölge). **Karşılaştırma:** her ölçüt için KY − BY ve YA − DY ortalama farkı (A1'de pay farkı); DY = bu 54 karodaki bütün DY binaları. %95 GA: bu karoların bloklarıyla (manifestteki 3×3 bloklar) blok bootstrap, 10.000 çekim, tohum 0, yüzdelik aralık. **İkincil:** alan çeyreğine göre standartlaştırılmış fark (çeyrekler bütün test binalarından; BY ve DY, çeyrek payları KY ve YA'nınkine eşit olacak biçimde ağırlıklandırılır), çünkü alan recall ile güçlü ilişkili. 6 ölçüt × 2 karşılaştırma keşif amaçlıdır, çoklu karşılaştırma düzeltmesi yapılmaz. **Sınır:** A1 yalnız aynı karodaki binaları görür; SAR ölçütleri modelin gördüğü sinyalin kaba bir özetidir; karolar örneklemdeki binalara göre seçildi, karşılaştırma bu karolar içindedir.
    - **(B) Kısa etiket incelemesi.** Binalar: kimlik sırasına göre (kimlikler önceden sabitlenmiş rastgele gösterim sırasındaki ilk görünüşü izler, gruptan bağımsız) ilk 20 KY, ilk 20 BY, ilk 20 YA ve bu 20 YA'nın DY eşleri; 80 bina. Gösterim sırası `order.json`'un bu binalara süzülmüş hali (89 gösterim, 9 tekrar). Sayfada olay öncesi ve olay sonrası optik (değişiklik 3'teki Maxar kesitleri), açılıp kapanan ayak izi; SAR gizli (istenirse açılır); etiket, grup ve model tahmini gizli. Tek soru: S5 ("Olay sonrası optiğe göre bina: sağlam / hasarlı / yıkılmış / karar veremiyorum"), 1–4 tuşlarıyla. Cevaplar yeni `check` koleksiyonuna yazılır (`check/<item>`, tekrar `<item>r`). **Analiz:** grup başına "yıkılmış" deme payı ("karar veremiyorum" dışında) ve "karar veremiyorum" payı; KY − BY (gruplar içinde bağımsız yeniden örnekleme) ve YA − DY (eşler birlikte), 10.000 çekim, tohum 0; cevap × BRIGHT etiketi tablosu; 9 tekrarda aynı cevabı verme payı. **Yorum:** etiketler doğru ve değerlendirme isabetliyse KY ≈ BY ve YA ≈ DY beklenir; KY'de BY'den belirgin düşük "yıkılmış" payı, kaçırılan yıkılmışların olay sonrası optikte de yıkılmış görünmediğini gösterir (etiket şüphesi ya da yukarıdan görünmeyen yıkım). **Sınır:** 20'şer bina, aralıklar geniş; değerlendirici uzman değil; bazı yıkım türleri (ör. ara kat çökmesi) yukarıdan sağlam görünebilir; Maxar çekimleri eğik. Bu, bağımsız bir etiket doğrulaması değil, etiket şüphesinin kaba bir ölçüsüdür.
- **Harita modeli (danışman revizyonu, Emirhan onayladı, 9 Kasım):** Haritadaki modeller önceden sabittir: üç kolun %5 bütçedeki tohum 0 modelleri, her biri ayrı katman; açılışta rastgele kol. Test başarısına göre model seçilmez. Haritada uyarı: "Bu harita araştırma amaçlı geliştirilmiş bir prototiptir. Gösterilen tahminler resmî bina hasar tespit sonuçları değildir." Lisans: Türkiye etiketleri ve optik CC BY-NC 4.0, SAR CC BY 4.0 (Zenodo 20072020 açıklaması); ticari olmayan kullanım, atıf, ham görüntü dağıtılmaz.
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
  - K2 ve K3 aynı miktarda eğitilir (3 epoch).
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
- **K4'ün öne alınan ölçümü (28 Aralık 2026; kod yazılmadan ve sonuç görülmeden yazıldı):**
  - **Neden önce K4:** Yeniden eğitim gerektirmiyor, yalnız tahmin. K2 ve K3'ün eğitimi Ocak'ta.
  - **Model:** K1, yani P1 üst sınırının 3 tohumdaki son modelleri (`model_final.pth`, 3. epoch).
  - **Girdi:** Test karolarının hepsi. Olay öncesi optik, normalize edilmiş uzayda sıfır tensör; SAR değişmez. Tahmin fp32, TTA yok; bina tahmini K1'deki ağırlıklı oyla.
  - **Sağlama:** Aynı notebook K1'i optik açıkken yeniden ölçer. Tahmini değişen test binası tohum başına en fazla %0,1 (26 bina) olmalı; daha fazlaysa yanlış model ya da kod sürümü kullanılmış sayılır ve K4 raporlanmaz.
  - **Raporlanan:** Tohum başına ve 3 tohum ortalaması: yıkılmış recall, kesinlik, F1, AUC, AP; hasarlı recall, makro F1, "yıkılmış" denen bina sayısı, karışıklık matrisi. K4 − K1 farkı için %95 blok bootstrap güven aralığı (yıkılmış recall'da yıkılmış içeren 23 blok, F1'de 34 blok; H1 ile aynı birimler ve çekimler).
  - **Karar kuralı yok:** H3, K3 − K2 üzerine kurulu. K4 açıklayıcıdır: eğitilmiş modelin optiğe ne kadar dayandığını ölçer. Model optiksiz girdiyi eğitimde hiç görmediği için K4, "optik yokken ulaşılabilecek başarı" diye yorumlanmaz; o soruyu K2 ve K3 cevaplar.

## 9. Tam koşu matrisi ve GPU saati
**Kullanılan oranlar (P0 deneme koşusu, 3 Kasım; `scripts/estimate_gpu_hours.py`):**
- Eğitim: örnek başına 0,261 sn (DamageFormer, fp16, batch 4; gerçek kırpıntı ve veri okuma dahil).
- Test değerlendirmesi: karo başına 0,905 sn (fp32, bina özetleri dahil).
- Havuz geçişi ve seçim: karo başına 0,328 sn (fp16, öznitelikler dahil).
- F3'teki ilk tahmin F2 oranlarıyla yapılmıştı; betikte `--rates f2` ile hâlâ hesaplanabilir.

**Varsayımlar:**
- %30 ek pay.
- Koşular ikişer ikişer yan yana: iki GPU'da 1,82 kat iş hızı ölçüldü. Kota duvar saatiyle 1× düşüyor.
- Haftalık kota 30 saat.
- Tablo, en pahalı aday olan E = 10 ile hesaplandı.
- Noto testi 14 karo (P0 bölmesi). Bina düzeyine aktarım kararı Noto'nun 70 karosunda, yalnız tahminle.

**P0 kararları (4 Kasım, Emirhan onayıyla):** GPU, projeden kısma gerekçesi olmayacak. Bu yüzden üst sınır ve RQ3'ün bütün havuz koşulları 3 epoch; Noto'daki bütün P1 kararları 3 tohum; kayıpta sınıf ağırlığı P1'e beşinci ayar olarak eklendi (Bölüm 4). Hedef asgari plan değil, bütün plan.

| Plan | Deney | Eğitim örneği | T4 saati | %30 paylı | Kota saati (ikili) | Kümülatif kota saati |
|---|---|---|---|---|---|---|
| Asgari | P1 alt sınır: zero-shot, test | 0 | 0,1 | 0,1 | 0,0 | 0,0 |
| Asgari | P1 üst sınır: bütün havuz, 3 epoch × 3 tohum | 762.012 | 55,4 | 72,1 | 39,6 | 39,6 |
| Asgari | P1 bina düzeyine aktarım: Noto'yu görmemiş modelle Noto'da tahmin | 0 | 0,0 | 0,0 | 0,0 | 39,7 |
| Asgari | P1 Noto vekil hedef: 3 E × 2 ρ × 3 tohum | 485.760 | 35,4 | 46,1 | 25,3 | 65,0 |
| Asgari | P1 Noto arka plan maskesi: 3 tohum | 136.200 | 9,9 | 12,9 | 7,1 | 72,0 |
| Asgari | P1 Noto kayıpta sınıf ağırlığı: 3 tohum | 136.200 | 9,9 | 12,9 | 7,1 | 79,1 |
| Asgari | P3 çekirdek: 3 kol × 3 tohum, %1→%5 | 717.780 | 55,7 | 72,4 | 39,8 | 118,9 |
| G1 | Tohum 4 ve 5 | 478.520 | 37,1 | 48,3 | 26,5 | 145,4 |
| G2 | Hibrit kol, 3 tohum | 230.790 | 18,0 | 23,5 | 12,9 | 158,3 |
| G3 | RQ3 bütün havuz: K2, K3 × 3 epoch × 3 tohum | 1.524.024 | 111,2 | 144,6 | 79,4 | 237,8 |
| G4 | %7,5–%20 bütçeleri: 3 kol × 3 tohum | 720.000 | 55,9 | 72,7 | 39,9 | 277,7 |
| G5 | RQ2 küçültülmüş: 3 havuz × 1 tohum | 300.000 | 22,1 | 28,7 | 15,8 | 293,5 |
| G6 | %5'te sıfırdan eğitim: 3 kol × 3 tohum | 768.600 | 56,3 | 73,1 | 40,2 | 333,7 |
| G7 | RQ3 %5'te: K1–K3 yeniden eğitim × 3 tohum | 768.600 | 56,4 | 73,3 | 40,3 | 374,0 |

**Sayım ayrıntıları:**
- **P3 çekirdeği, tohum başına:**
  - Ortak tur-0 eğitimi + 3 kol × 4 tur eğitim.
  - 13 test değerlendirmesi (ortak tur 0 + 3 kol × 4 tur).
  - 7 havuz geçişi (ortak tur 0 + entropi ve k-center × 3 tur).
- **G4:** Her kol ve tohum için 4 tur ekler; bu bütçelerde her tur 20.000 örnekle sınırlı.

**Sonuç:**
- **Asgari plan:** 118,9 kota saati, yani haftalık kotanın 4,0 haftası.
- **Bütün plan:** 374,0 kota saati (12,5 hafta). Ocak–Nisan 2027'deki yaklaşık 17 haftaya yalnız Kaggle kotasıyla sığıyor. Genişletmeler ROADMAP Bölüm 2'deki sırayla eklenir.
- **Önceki hesaplar:** F3'te F2 oranlarıyla 67 / 249; P0 oranlarıyla 75,1 / 277,5. Farkın yaklaşık 79 saati 3 epoch'tan (üst sınır ve G3), 18 saati Noto'daki üçüncü tohumla sınıf ağırlığı satırından geliyor.
- **Yedek hesaplama:** Kota darboğaz olursa Colab (Google AI Pro, ayda 200 işlem birimi). Bir işlem biriminin saat karşılığı resmi olarak yazılmıyor; ölçülmeden plana katılmaz.
- **E'ye göre P3 çekirdeği:** E = 2'de 19,5, E = 5'te 42,5, E = 10'da 55,7 T4 saati (pay hariç).
- **Oturum sınırı (12 saat):** En uzun tek eğitim, 3 epoch'luk üst sınır: tohum başına yaklaşık 18,4 saat (254.004 × 0,261 sn). G3 koşuları da aynı uzunlukta. Bunlar iki oturuma bölünür; kaldığı yerden devam (her 500 batch'te checkpoint) bunun için var. Diğer bütün eğitimler tek oturuma sığıyor.
- **Çıktı alanı (20 GB):** Her koşunun yalnız son tam checkpoint'i (793 MB) tutulur. Turların model ağırlıkları değil, bina düzeyi tahminleri saklanır.

## 10. Kayıt
`experiments.csv` dosyasında her koşu ve tur için bir satır tutulur. Sütunlar:
- koşu kimliği, deney, kol, tohum, tur, N_L, eğitim örneği, E, ρ
- konfigürasyon hash'i, git commit'i, manifest SHA-256'sı, BRIGHT commit'i, torch sürümü, GPU
- durum, yıkılmış recall ve diğer ölçütler

**Eğitim tanısı (6 Kasım, s2'den itibaren):** Her tur `train_log_r{r}.json` (20 noktalı kayıp eğrisi) ve `labelled_buildings_r{r}.csv` yazılır; sonuç dosyasına etiketli binalardaki ölçütler (`labelled_*`) eklenir. Amaç underfitting ile overfitting'i ayırt etmektir. Bu kayıtlar seçim kurallarına girmez ve eğitimi değiştirmez. Arka plan notebook'undan itibaren etiketli karolardaki hiç açılmamış binalar da ölçülür (`unopened_buildings_r{r}.csv`, `unopened_*`). Sıfır örnekli modelin test bina tahminleri `zero_shot_test_buildings.csv` dosyasına yazılır.

Kurallar ROADMAP Bölüm 8 ve P0'da.

## 11. Araştırma sorusu → deney → ölçüt → karar
| Soru | Deney | Ölçüt | Karar kuralı |
|---|---|---|---|
| RQ1 / H1 | P3 çekirdeği (asgari plan) | %5'te test yıkılmış recall'ı; Δ = strateji − rastgele | Bölüm 7: Bonferroni'li %97,5 blok bootstrap alt sınırı > 0 ve Δ bütün tohumlarda > 0 |
| RQ1, sınıf bileşimi kontrolü | Eşlenmiş rastgele kollar R(entropi), R(k-center) × 3 tohum | %5'te test yıkılmış recall'ı; Δ_seçim = strateji − eşlenmiş rastgele | Bölüm 7: Bonferroni'li %97,5 blok bootstrap alt sınırı > 0 ve Δ_seçim bütün tohumlarda > 0 |
| RQ1, tahmine göre tabakalı rastgele | `stratified` kolu × 3 tohum | %5'te test yıkılmış F1'i; D = tabakalı − strateji | Bölüm 7: Bonferroni'li %97,5 aralık (34 blok); daha iyi / kötü değil (−3 puan marjı) / daha kötü / ayırt edilemedi |
| RQ2 / H2 (keşif) | G5 | Zero-shot ve %5 rastgele ince ayarda test yıkılmış recall'ı | Karar kuralı yok; etki büyüklüğü ve blok bootstrap aralığı |
| RQ3 / H3 | G3, G7 | Optik sıfırken test yıkılmış recall'ı; K3 − K2 | Bölüm 8: %95 alt sınır > −3 puan ve bütün tohumlarda > −3 puan |
