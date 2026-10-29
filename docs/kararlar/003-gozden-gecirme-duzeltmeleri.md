# 003 · Gözden geçirme düzeltmeleri

**Tarih:** 29 Ekim 2026

## Bağlam
Plan v2 yeniden incelendi. Bazı bilgiler kaynağından doğrulandı:
- **Zenodo 15349462:** Türkiye ve Noto için, o olayları hiç görmemiş DamageFormer ve U-Net modelleri var.
- **SİU 2027:** Son gün 1 Şubat 2027; en fazla 4 sayfa; yalnız Türkçe.
- **Smart Transfer (Li vd., arXiv 2604.02627):** Makale gerçekten var.

İncelemede iki hata ve üç açık bulundu.

## Düzeltmeler
1. **İstatistik karar kuralı (hata).**
   - "Holm ile düzeltilmiş güven aralığı" ifadesi tutarsızdı. Holm, p-değerleri için tanımlı bir yöntemdir. Güven aralıkları artık Bonferroni ile %97,5 düzeyinde hesaplanacak.
   - Karar yalnız test belirsizliğine bakıyordu; tohum belirsizliği karara girmiyordu. Yeni kural: H1 için hem güven aralığının alt sınırı sıfırın üstünde olmalı, hem de fark bütün tohumlarda pozitif olmalı.
   - Bu madde 002'deki istatistik kararının yerine geçer.
2. **Kaynak bilgisinin unutulması (açık).** Az etiketle yalnız Türkiye verisinde ince ayar, modelin kaynak bilgisini bozup sıfır örnekli modelden kötü sonuç vermesine yol açabilir. Kaynak olay karolarıyla karışık ince ayar seçeneği eklendi.
3. **Türkiye'de doğrulama seti olmamasının bedeli (açık).** Eğitim miktarı kuralı yanlış seçilirse bütün kollar birlikte bozulur. Bu yüzden kural ve ince ayar verisi P1'de Noto depremi "vekil hedef" alınarak seçilecek. Noto'yu görmemiş hazır modelle aynı protokol uygulanacak; Türkiye test etiketleri hiç görülmeyecek.
4. **RQ2'nin hesaplama maliyeti (açık).** Her havuz için tam eğitim gerekiyor. Tek T4'te bu, haftalık ücretsiz kotayı aşabilir. Bu yüzden RQ2 başvuruda ayrı bir iş paketi olmayacak, "ek analiz" olarak yazılacak. F2'den sonra küçültülecek ya da çıkarılacak.
5. **Yayın hedefi (hata).** SİU 2027 Türkçe ve 1 Şubat'ta kapanıyor; asgari planın ana deneyi o tarihe yetişmez. Ana hedef UBMK/ASYU 2027 oldu. SİU yalnız erken sonuçlar yetişirse denenecek.
