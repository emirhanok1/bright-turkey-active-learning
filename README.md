# Optik ve SAR ile Deprem Sonrası Bina Hasar Tespiti: 2023 Türkiye Depreminde Az Etiketle Uyarlama

Emirhan Oktay · Bitirme Projesi, Bilişim Sistemleri Mühendisliği, Kocaeli Üniversitesi · Danışman: Doç. Dr. Zeynep Hilal Kilimci

Bu proje, 2023 Türkiye depreminden sonra bina hasar haritası çıkarılırken uzmanın sınırlı etiketleme emeğinin hangi binalara harcanması gerektiğini sınar. Model, afet öncesi optik ve afet sonrası radar (SAR) görüntülerinden her binayı hasarsız, hasarlı ya da yıkılmış olarak sınıflandırır. Etiketlenecek binaları belirsizliğe (entropi) ya da çeşitliliğe (k-merkez) göre seçmek, rastgele seçimle karşılaştırılır.

**Web haritası:** https://bright-turkiye-hasar-haritasi.vercel.app (test alanı, bina bina; araştırma amaçlı prototip)

## Ne yapıldı

- **Veri:** [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) veri kümesinin Türkiye bölümü: 1.001 karo, 119.714 bina (114.777 hasarsız, 3.080 hasarlı, 1.857 yıkılmış).
- **Model:** BRIGHT'ın DamageFormer modeli. Başlangıç ağırlıkları Türkiye'yi hiç görmemiş yayımlanmış modeldir; her turda etiketi açılan binalarla ince ayar yapılır.
- **Bölme:** Karolar 3×3'lük coğrafi bloklara ayrıldı; 34 blok test alanı, çevresinde 100 m tampon. Aday havuzu 84.668 bina, test alanı 26.326 bina (450'si yıkılmış).
- **Ayarlar:** Türkiye etiketlerine bakmadan, vekil hedef olarak 2024 Noto depreminde seçilip sabitlendi.
- **Aktif öğrenme:** Havuzun %1'i rastgele etiketlenir, sonra dört turda %5'e (4.233 bina) çıkılır. Yöntemler: rastgele, entropi, k-merkez. Deney beş tohumla tekrarlandı.
- **Karar kuralı:** Sonuçlardan önce [deney protokolüne](docs/EXPERIMENT_PROTOCOL.md) yazıldı. Belirsizlik, test blokları üzerinde blok bootstrap ile hesaplanır.

## Ana sonuçlar

%5 bütçede, test alanında (beş tekrarın ortalaması; üst sınır üç tekrar):

| Yöntem | Etiketlenen yıkılmış | Yıkılmış duyarlılığı | Kesinlik | AP |
|---|---|---|---|---|
| Rastgele | 70 | %9,4 | %21,3 | 0,097 |
| Entropi | 332 | %22,6 | %32,9 | 0,210 |
| k-merkez | 221 | %23,6 | %32,2 | 0,230 |
| Üst sınır (bütün havuz) | 1.279 | %32,2 | %43,8 | 0,377 |

- **H1 destekleniyor:** Rastgele seçime göre fark entropide +13,2 puan (%97,5 aralık +6,4 / +18,1), k-merkezde +14,2 puan (+5,5 / +23,3); fark beş tekrarın hepsinde pozitif, kesinlik düşmüyor.
- **Kazancın kaynağı:** Sınıf sayıları eşlenmiş rastgele kontrol, duyarlılık kazancının daha çok yıkılmış bina etiketlenmesinden, kesinlik ve sıralama kazancının seçimin kendisinden geldiğini gösterdi.
- **Optiğe bağımlılık:** Test sırasında afet öncesi optik kapatılınca üst sınırın duyarlılığı %32,2'den %1,3'e düşüyor; sıralama (AUC) 0,908'den 0,855'e iniyor.
- **Hata analizi:** Kaçırılan yıkılmış binalar SAR'da daha koyu ve sağlam binalara benziyor; afet sonrası optikte ise yıkılmış görünüyorlar.
- **Denetim:** Modelin en olası gördüğü 100 bina denetlendiğinde k-merkez modeliyle ortalama 54 yıkılmış bina bulunuyor; rastgele denetimde bu sayı 1,7.

## Depo yapısı

| Klasör | İçerik |
|---|---|
| `src/bright_al/` | Python paketi: veri okuma, bölme, model kurulumu, aktif öğrenme döngüsü, değerlendirme, istatistik |
| `tests/` | pytest testleri |
| `scripts/` | Bölme, karar betikleri, analizler (sayım, hata, komşuluk, optik kapalı test) ve harita dışa aktarımı |
| `notebooks/` | Kaggle notebook'ları; `build_notebooks.py` ile üretilir |
| `splits/` | Sabit bölme dosyaları (`split_manifest.csv`) |
| `docs/` | Deney protokolü, yol haritası, ilerleme, kararlar, veri özeti |
| `pages/damage_map/` | Web haritasının sayfası |

## Çalıştırma

```
pip install -r requirements.txt
python -m pytest
```

- BRIGHT'ın kodu bulunmuyorsa (`BRIGHT_ROOT` ortam değişkeni) modelle ilgili testler atlanır.
- Eğitimler Kaggle'da iki T4 GPU ile çalışır. Notebook'lar kodu bu depodan çeker; veri, Kaggle veri seti olarak eklenir (`notebooks/f2_data_prep.ipynb`, `notebooks/p0_sources_prep.ipynb`).
- Karar betikleri kayıtlı koşu çıktılarını okur, örneğin `python scripts/p3_decision.py --roots <koşu klasörleri> --out decision.json`.
- `scripts/export_map_layers.py` ve `scripts/fetch_post_optical.py` için ayrıca `rasterio` ve `pyproj` gerekir.

## Veri ve lisans

Görüntüler, etiketler ve model ağırlıkları bu depoda yer almaz.

- **Etiketler:** BRIGHT bina düzeyi etiketleri, Zenodo kaydı 20072020.
- **Model ağırlıkları:** BRIGHT'ın yayımladığı modeller, Zenodo kaydı 15349462.
- **Görüntüler:** BRIGHT'ın Hugging Face yansısı; dosyaların asıl arşivle aynı olduğu boyut ve CRC32 ile doğrulandı.
- **Lisans:** BRIGHT'ta optik görüntüler ve etiketler CC BY-NC 4.0, SAR görüntüleri CC BY 4.0 lisanslıdır. Hata analizinde gözle inceleme için kullanılan afet sonrası optik görüntüler Maxar Open Data programındandır (CC BY-NC 4.0); modele verilmemiştir. Çalışma ticari olmayan akademik bir çalışmadır.

Kaynak: Chen, H. vd. 2025. "BRIGHT: A Globally Distributed Multimodal Building Damage Assessment Dataset with Very-High-Resolution for All-Weather Disaster Response", Earth System Science Data, 17 (11), 6217-6253. DOI: 10.5194/essd-17-6217-2025

## Belgeler

- [Deney protokolü](docs/EXPERIMENT_PROTOCOL.md): karar kuralları ve analizler, sonuçlardan önce yazıldı
- [İlerleme](docs/PROGRESS.md)
- [Yol haritası](docs/ROADMAP.md)
- [Kararlar](docs/decisions/)
- [Veri özeti](docs/data_summary.md)

## Durum

2. ara rapor Aralık 2026'da hazırlandı. Bitirme projesi bu dönem tamamlanıyor. Projeye devam edilirse sıradaki adımlar optiksiz eğitim (K2, K3) ve karar eşiğinin ayrı bir doğrulama bloğunda seçilmesidir.
