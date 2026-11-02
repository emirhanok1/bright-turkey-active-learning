# 002 · Etiket bütçesi, doğrulama ve maskeleme

**Tarih:** 29 Ekim 2026

## Bağlam
Plan gözden geçirilirken üç belirsizlik ortaya çıktı:
- "Bütçenin paydası aday havuzudur" kuralı ile "doğrulama etiketleri de bütçeden sayılır" kuralı birbiriyle çelişiyordu.
- Bir bina seçildiğinde kayba hangi piksellerin gireceği tanımlı değildi.
- İstatistiksel karar dili ("kabul/ret") ve yeterlilik ölçütleri belirsizdi.

## Karar
- **Türkiye'de ayrı doğrulama seti yok.** Türkiye etiketleri yalnız iki yerde kullanılır: aktif öğrenmenin açtığı sorgu etiketleri ve test.
  - Tasarım kararları Türkiye dışı olayların doğrulama verisinde verilir: bina düzeyine aktarım, arka plan maskesi, eğitim miktarı kuralı.
  - Tur içinde erken durdurma ve checkpoint seçimi yok; son ağırlıklar kullanılır.
  - Sonuç olarak toplam etiketleme maliyeti, sorgu bütçesine eşittir.
- **Eğitim maskesi:**
  - etiketi açılmış bina pikselleri → binanın sınıfı
  - etiketi açılmamış bina pikselleri → yok sayılır
  - ayak izi dışı → arka plan
- **Bina tahmini:** Arka plan dışındaki üç sınıfın normalize olasılıkları ayak izi içinde ortalanır.
- **İstatistik** (karar kuralı 003 ile değiştirildi): Birincil karşılaştırma, %5'te (strateji − rastgele) yıkılmış recall farkıdır.
  - Tohum değişkenliği ayrı raporlanır.
  - Test belirsizliği blok bootstrap ile hesaplanır; birim test bloğudur.
  - Holm düzeltmesi uygulanır.
  - Sonuç "desteklendi / desteklenmedi" diliyle, etki büyüklüğü ve güven aralığıyla verilir.
- **Yeterlilik hedefleri:** Testte en az 300 yıkılmış bina, en az 15 bağımsız blok, en az 2 şehir.
- **Kapsam:** RQ1 tek birincil hedef. Asgari tamamlanabilir plan ve sıralı genişletmeler tanımlandı.

## Gerekçe
- **Doğrulama:** Türkiye'de doğrulama seti olsaydı, yıkılmış bina sayısının anlamlı olması için %5'lik sorgu bütçesinden büyük olması gerekirdi. Bu da "az etiket" iddiasını zayıflatırdı. Türkiye dışı verilerle karar vermek yeni bir afetteki gerçek durumu yansıtır ve bütün kolları eşit etkiler.
- **Maskeleme:** Afet öncesi bina ayak izleri gerçek bir afette de bilinir. Bu yüzden arka plan bilgisi etiket bütçesine sayılmaz.
