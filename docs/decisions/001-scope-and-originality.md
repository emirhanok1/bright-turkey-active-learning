# 001 · Kapsam ve özgünlük

**Tarih:** 29 Ekim 2026

## Bağlam
BRIGHT makalesi Türkiye'yi zaten olaylar arası testte kullanıyor. Makalenin Tablo 10'una göre sıfır örnekli ve tek örnekli mIoU:
- DamageFormer: 37,20 / 40,27
- ChangeMamba: 41,28 / 42,80

Depremden depreme aktarım LEViM-Net (Remote Sensing, 2026) tarafından da çalışılmış. Türkiye 2023 depremi için optik, SAR ve füzyon temelli başka çalışmalar da var:
- Macchiarulo vd. 2025: VHR SAR
- BDANet 2023: xBD'den aktarım
- Li vd. 2026: Türkiye içinde bölgesel aktarım

Afet hasarında aktif öğrenme sınırlı ve dağınık:
- Sendai için optik + SAR ile SVM (2022)
- xView2 üzerinde çalışmalar
- HASTE 2026 (yalnız rastgele etiket eğrileri)

## Karar
- **Ana katkı (RQ1):** Türkiye 2023 BRIGHT bina etiketlerinde, coğrafi olarak ayrılmış sabit test alanı ve eşit bina etiket bütçesiyle aktif öğrenme stratejilerinin rastgele seçime karşı kontrollü karşılaştırması.
- **İkincil katkılar:**
  - RQ2: eşit büyüklükteki kaynak havuzlarıyla afet türü etkisi
  - RQ3: afet öncesi optik yokken yalnız SAR ve modality dropout

## Gerekçe
"Türkiye'de sıfır örnekli test" tek başına yeni değil. Bina bütçeli, coğrafi bölmeli, tekrarlı aktif öğrenme karşılaştırmasına yapılan taramalarda rastlanmadı. Bu yüzden katkı "bildiğimiz kadarıyla" ifadesiyle ve en yakın çalışmalarla farkı belirtilerek yazılacak; "ilk kez" denmeyecek.
