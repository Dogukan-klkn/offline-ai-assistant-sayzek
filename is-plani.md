# YMH455 BİTİRME PROJESİ İŞ PLANI

**Öğrencinin No, Adı Soyadı:** ______________________________

**Proje Konusu:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı

---

| İP No | İş Paketinin Adı | İş Paketi Kapsamında Yapılacaklar | İş Paketinin Çıktısı |
|:---:|---|---|---|
| **1** | Proje tanımı ve gereksinim analizi | Projenin amacı, kapsamı ve kısıtları (offline çalışma, kısıtlı donanım) netleştirilir; fonksiyonel ve fonksiyonel olmayan gereksinimler listelenir. | Proje tanım ve gereksinim dokümanı. |
| **2** | Literatür taraması ve teknoloji yığını seçimi | Kapalı ağda görüntü analizi, nesne tespiti ve edge yapay zekâ çalışmaları incelenir; kullanılacak açık kaynak araçlar (YOLO, ByteTrack, ONNX, VLM) karşılaştırılarak belirlenir. | Literatür özeti ve teknoloji yığını kararı. |
| **3** | Sistem mimarisi tasarımı | Uçtan uca sistem mimarisi (veri girişi → iyileştirme → tespit → takip → kural motoru → asistan → panel) katmanlar hâlinde tasarlanır ve diyagramlanır. | Onaylanmış sistem mimarisi tasarımı. |
| **4** | Geliştirme ortamının kurulumu | Proje dizin yapısı, sanal ortam (Conda/venv) ve bağımlılıklar kurulur; sürüm kontrolü (git) ve kod iskeleti oluşturulur. | Çalışır geliştirme ortamı ve proje iskeleti. |
| **5** | Veri seti araştırması ve hazır model ile ön deneme (PoC) | Açık kaynak termal/İHA veri setleri (FLIR, VisDrone, HIT-UAV) araştırılıp listelenir; önceden eğitilmiş (pretrained) YOLO modeli örnek görüntüler üzerinde çalıştırılarak kavram ispatı yapılır. | Veri seti envanteri ve çalışan ön deneme (PoC) demosu. |
| **6** | Veri setinin derlenmesi, etiketlenmesi ve ön işlenmesi | Veri setleri temin edilir; proje sınıf şemasına (insan, hayvan, araç, silah, teçhizat) göre eşleştirilir; temizlenir, bölünür ve augmentation uygulanır. | Eğitime hazır, etiketlenmiş veri seti. |
| **7** | Nesne tespit modelinin (YOLO) eğitimi | YOLO modeli hazırlanan veri seti ile transfer learning yöntemiyle yeniden eğitilir; eğitim süreci ve parametreleri kayıt altına alınır. | Eğitilmiş nesne tespit modeli. |
| **8** | Model değerlendirme ve optimizasyon | Model mAP, precision/recall ve karışıklık matrisi ile değerlendirilir; hata analizi ve hiperparametre ayarı ile doğruluk iyileştirilir. | Değerlendirme raporu ve optimize model. |
| **9** | Çoklu nesne takibi (ByteTrack) entegrasyonu | Tespit çıktıları ByteTrack algoritmasına bağlanır; nesnelere kalıcı kimlik (ID) atanır ve yörünge çıkarılır. | Tespit + takip entegre çıkarım hattı. |
| **10** | Model sıkıştırma (quantization) ve görüntü iyileştirme | Model ONNX'e dönüştürülüp INT8 quantization ile hızlandırılır; termal görüntü için kontrast iyileştirme ve gürültü azaltma modülü geliştirilir. | Quantize model + görüntü iyileştirme modülü. |
| **11** | VLM asistanı ve backend geliştirme | Offline görüntü-dil modeli (Qwen2-VL/LLaVA) quantize edilerek entegre edilir; FastAPI backend, kural motoru, yerel veritabanı ve WebSocket akış API'si geliştirilir. | Çalışan VLM asistan + backend servisi. |
| **12** | Web panel, uçtan uca entegrasyon ve tez | React karar destek paneli geliştirilir; tüm modüller birleştirilip kapalı ağda uçtan uca test edilir; sonuçlar raporlanır ve bitirme tezi yazılır. | Çalışır uçtan uca sistem, test raporu ve bitirme tezi. |
