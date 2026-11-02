# 004 · Teknik başlangıç ve yenilik araştırmasının doğrulanması

**Tarih:** 29 Ekim 2026

## Bağlam
Teknik başlangıç, hesaplama sınırları ve yenilik üzerine bir dış araştırma raporu hazırlandı. Rapordaki iddialar tek tek birincil kaynağından kontrol edildi: makale tam metinleri, Crossref, OpenAlex, Zenodo API'si, GitHub kodu ve resmî platform dokümanları.

**Genel sonuç:**
- Uydurma bağlantı çıkmadı.
- BRIGHT makalesindeki rakamların hepsi doğru.
- Hatalar çoğunlukla sayıların yanlış çerçevelenmesinden kaynaklanıyor: bileşik skorun F1 diye verilmesi, doğrulama sonucunun test sonucu diye verilmesi gibi.

## Doğrulanan ve plana giren bilgiler
1. **Noto vekil hedef olarak kullanılabilir.**
   - Etiketler açık: 79 karo.
   - Instance etiketleri 70 karoda var: 6.981 bina (5.907 hasarsız / 283 hasarlı / 791 yıkılmış).
   - Holdout karolarının instance etiketi yok.
2. **Veri kaynağı netleşti.** Zenodo 14619797'nin 2.4 sürümü (kayıt 20072020): `cvprw26_trainval_instance_labels.zip` ve `target.zip`.
3. **Kaggle sınırları (resmî dokümanlar):**
   - oturum en fazla 12 saat
   - haftalık GPU kotası 30 saat ya da biraz fazlası
   - 20 GB kalıcı çıktı alanı
   - tek P100 ya da iki T4
   - boşta kalma süresi için dokümanlar çelişiyor (20 ve 60 dakika)
   - iki GPU'nun kotaya nasıl sayıldığı yazmıyor; F2'de ölçülecek
4. **Önceki aktif öğrenme kanıtı olumsuz ya da karışık.**
   - Dankers (2023, Tilburg yüksek lisans tezi): xBD'nin beş rüzgâr kaynaklı olayında, BALD, BatchBALD ve WAAL rastgele seçimi geçemedi.
   - Hava görüntülerindeki bir çalışmada (Yang vd. 2025) yalnız özet doğrulanabildi.
   - H1 değişmiyor. Ancak "aktif öğrenme rastgeleyi geçemez" riskinin olasılığı orta–yüksek oldu. Başvuruda bu karışık kanıt, sorunun neden açık olduğunun gerekçesi olarak kullanılır.
5. **Coğrafi ayrık testin gerekçesi güçlendi.**
   - Russo vd. (2026, IEEE JSTARS, Türkiye, SAR): şehir dışı testte hasarlı sınıf F1'i 0,17–0,38'e düşüyor. Aynı modelin rastgele çapraz doğrulamada kappa değeri 0,85–0,87.
   - Macchiarulo vd. (2025): bölge dışı testte genel doğruluk %53–72.
6. **BRIGHT üzerinde aktif öğrenme yapan çalışmaya rastlanmadı.**
   - Taranan kaynaklar: OpenAlex'te BRIGHT'a atıf yapan 79 tekil çalışma ve arXiv aramaları.
   - Bu bir yokluk ispatı değildir; "ilk kez" yine denmez.
7. **Yakın çalışma riski.**
   - U2AL (Bonn Üniversitesi): sıralı hasar sınıfları için aktif öğrenme yöntemi.
   - Durumu "yayın için gönderildi"; içeriği henüz açık değil.
   - Başvurudan önce yeniden aranacak.

## Bilerek plana alınmayanlar
- **Kayıp fonksiyonu karşılaştırmaları** (focal, Dice, sınıf ağırlıkları): Kollar arasında BRIGHT tarifi (CE + Lovász-Softmax) sabit kalır. Kayıp değişikliği birincil soruyu bulandırır, hesaplama bütçesini de tüketir.
- **Sözde etiket ve yarışma hileleri** (TTA, topluluk modeli, son işlem): Birincil soru seçim stratejisi; bunlar bütün kolları birlikte değiştirir.
- **Ayrı deney takip servisleri ve epoch ortası devam:** CSV günlüğü ve tur sonu checkpoint'i yeterli.

## Kıyas için kullanılmayacak rakamlar
- **LEViM-Net'in Türkiye "F1 %80,49" değeri:** Arka plan dahil bileşik bir skor (0,3 · konum + 0,7 · sınıflandırma). Türkiye'deki sınıf bazlı F1'leri hasarsız 60,2 / hasarlı 52,8 / yıkılmış 68,1. Makalenin kendi içinde de tutarsızlıklar var.
- **ADSFNet'in 71,36 / 73,98 değerleri:** Bunlar da F1 değil, bileşik skor.
- **Yarışma kodları:** Birinci ve ikinci takımın yayımlanmış kodu makalelerindeki tarifle uyuşmuyor ve iki repoda da lisans dosyası yok. Bu kodlar kullanılmaz.

## Güncelleme (2 Kasım 2026)
Kaggle P100'ü 15 Eylül 2026'da emekliye ayırdı. Kaggle'ın kaggle-api belgesi Eylül 2026 itibarıyla yalnız "GPU T4 ×2" listeliyor; Google Cloud'un P100 destek sonu duyurusu da aynı tarihi veriyor. 3. maddedeki "tek P100" seçeneği artık yok; hesaplama planları T4×2'ye göre.
