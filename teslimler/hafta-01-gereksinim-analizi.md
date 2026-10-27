# HAFTA 1 — Proje Tanımı ve Gereksinim Analizi

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı
**İş Paketi No:** 1
**Çıktı:** Proje tanım ve gereksinim dokümanı
**Tarih:** 2026-10-21

---

## 1. Proje Tanımı

İnternet erişiminin bulunmadığı **kapalı (iç) ağlarda** ve **kısıtlı donanım kaynaklarında** çalışabilen, tamamen **açık kaynak modeller** ile geliştirilecek, yapay zekâ destekli bir **görüntü asistanı** geliştirilecektir. Sistem; sabit ve hareketli (özellikle İHA) termal kameralardan alınan açık kaynaklı görüntüler üzerinde nesne tespiti, nesne takibi, görüntü iyileştirme ve hedef analizi yaparak kullanıcıya bir **karar destek sistemi** olarak hizmet verir. Kullanıcı sisteme doğal dilde sorular sorarak anlık yanıtlar alabilir.

## 2. Problem Tanımı

Harekât ortamının giderek daha mobil ve karmaşık hâle gelmesi; keşif ve gözetleme sistemlerinde nesne sınıflarının (insan, hayvan, araç, silah, teçhizat) doğru şekilde tespit edilmesini ve kıymetlendirilmesini kritik hâle getirmektedir. Ancak:

- Operasyon ortamlarında **internet/bulut erişimi genellikle yoktur** (air-gapped ağ).
- Uçta (edge) kullanılan donanımlar **kısıtlı işlem gücüne** sahiptir.
- Karmaşık derin öğrenme modellerini bu koşullarda çalıştırmak salt bir algoritma değil, bir **sistem mimarisi ve optimizasyon** problemidir.

Bu proje, bu üç kısıtı aynı anda karşılayan uçtan uca çalışır bir yazılım ürünü ortaya koymayı hedefler.

## 3. Projenin Amacı ve Hedefleri

**Ana Amaç:** Açık kaynak modelleri sıkıştırma (quantization) teknikleriyle kısıtlı donanıma uyarlayarak, kapalı ağda düşük gecikmeli çalışan, doğal dil arayüzlü bir görüntü asistanı geliştirmek.

**Hedefler:**
1. Termal/İHA görüntülerinde beş sınıfı (insan, hayvan, araç, silah, teçhizat) doğru tespit eden bir model eğitmek.
2. Tespit edilen nesneleri kalıcı kimlikle takip etmek (multi-object tracking).
3. Görüntü kalitesini artıran bir iyileştirme modülü geliştirmek.
4. Modeli sıkıştırarak (INT8 quantization) düşük gecikmeli çalışır hâle getirmek.
5. Kullanıcının doğal dilde soru sorabileceği offline bir asistan (VLM) sunmak.
6. Tüm sistemi internet erişimi olmadan çalışan bir web karar destek paneline bağlamak.

## 4. Proje Kapsamı

### Kapsam İçi (In Scope)
- Açık kaynak termal/İHA görüntü setleri ile model eğitimi.
- Nesne tespiti, takibi, görüntü iyileştirme ve karar destek kuralları.
- Offline görüntü-dil modeli (VLM) tabanlı doğal dil soru-cevap.
- Web tabanlı karar destek paneli.
- Tamamen offline (air-gapped) çalışabilirlik.

### Kapsam Dışı (Out of Scope)
- Gerçek askeri sensör/donanım entegrasyonu (yalnızca açık kaynak görüntü/video kullanılır).
- Bulut bağımlı herhangi bir servis.
- Otomatik angajman veya aktif hedefleme; sistem yalnızca **insana karar desteği** sağlar, karar vermez.

## 5. Paydaşlar (Stakeholders)

| Paydaş | Rol / Beklenti |
|--------|----------------|
| Öğrenci (geliştirici) | Sistemi uçtan uca tasarlar ve geliştirir. |
| Danışman öğretim üyesi | Proje yönlendirmesi, değerlendirme ve onay. |
| Son kullanıcı (operatör) | Canlı izleme yapar, doğal dilde sorgu sorar, karar desteği alır. |

## 6. Fonksiyonel Gereksinimler (FR)

| No | Gereksinim |
|----|-----------|
| FR-1 | Sistem; video dosyası, kamera akışı veya görüntü dizisini girdi olarak alabilmelidir. |
| FR-2 | Sistem; insan, hayvan, araç, silah ve teçhizat sınıflarını tespit edebilmelidir. |
| FR-3 | Sistem; tespit edilen nesnelere kalıcı kimlik (ID) atayıp takip edebilmelidir. |
| FR-4 | Sistem; termal görüntü kalitesini artıran bir iyileştirme işlemi uygulayabilmelidir. |
| FR-5 | Sistem; tespit/olayları zaman damgasıyla yerel veritabanına kaydedebilmelidir. |
| FR-6 | Sistem; tanımlı kurallara (eşik, bölge ihlali, sayım) göre uyarı üretebilmelidir. |
| FR-7 | Kullanıcı; sisteme doğal dilde soru sorabilmeli ve anlamlı yanıt alabilmelidir. |
| FR-8 | Sistem; canlı görüntü, metrik ve uyarıları bir web paneli üzerinden sunabilmelidir. |
| FR-9 | Sistem; internet erişimi olmadan (offline) tüm işlevleri yerine getirebilmelidir. |

## 7. Fonksiyonel Olmayan Gereksinimler (NFR)

| No | Gereksinim |
|----|-----------|
| NFR-1 | **Offline çalışma:** Tüm bileşenler air-gapped ortamda dış ağ gerektirmeden çalışmalıdır. |
| NFR-2 | **Performans:** Quantize model ile gerçek zamanlıya yakın işleme hızı sağlanmalıdır. |
| NFR-3 | **Kaynak verimliliği:** Model, kısıtlı GPU belleğinde çalışacak şekilde sıkıştırılmalıdır. |
| NFR-4 | **Düşük gecikme:** Doğal dil sorgularına kabul edilebilir sürede yanıt verilmelidir. |
| NFR-5 | **Modülerlik:** Tespit, takip, iyileştirme, asistan ve arayüz katmanları bağımsız olmalıdır. |
| NFR-6 | **Taşınabilirlik:** Sistem Docker/Conda ile air-gapped kuruluma uygun paketlenebilmelidir. |
| NFR-7 | **İzlenebilirlik:** Tüm analiz olayları denetlenebilir biçimde kayıt altına alınmalıdır. |
| NFR-8 | **Kullanılabilirlik:** Operatör, eğitim gerektirmeden paneli kullanabilmelidir. |

## 8. Kısıtlar (Constraints)

- Sistem **internet erişimi olmadan** çalışmak zorundadır.
- Yalnızca **açık kaynak** model ve kütüphaneler kullanılacaktır.
- Donanım hedefi: **CUDA destekli GPU'lu PC** (mimari ileride Jetson/CPU'ya taşınabilir olacak şekilde ONNX ara formatı kullanılır).
- Veriler yalnızca **açık kaynak** termal/İHA veri setlerinden sağlanacaktır.

## 9. Varsayımlar (Assumptions)

- Açık kaynak termal/İHA veri setleri (FLIR, VisDrone, HIT-UAV) erişilebilir ve kullanılabilir durumdadır.
- Geliştirme için CUDA destekli bir GPU mevcuttur.
- Açık kaynak VLM (Qwen2-VL/LLaVA) quantize edilerek hedef donanımda çalışabilir.

## 10. Temel Kullanım Senaryoları (Use Cases)

1. **Canlı tespit:** Operatör video akışını yükler; sistem nesneleri tespit edip panelde işaretler.
2. **Takip ve sayım:** Sistem, belirli bir bölgeden geçen araç/insan sayısını takip eder.
3. **Uyarı:** Tanımlı ilgi bölgesine (ROI) bir "silah" sınıfı girdiğinde sistem uyarı üretir.
4. **Doğal dil sorgu:** Operatör "son 5 dakikada kaç araç tespit edildi?" diye sorar; asistan yanıtlar.
5. **Hedef kıymetlendirme:** Operatör bir hedefi seçer; sistem sınıf/güven/konum bilgisini özetler.

## 11. Başarı Ölçütleri (Kabul Kriterleri)

- Beş sınıf için ölçülebilir tespit doğruluğu (mAP) raporlanabilir olmalıdır.
- Sistem, dış ağ tamamen kapalıyken uçtan uca çalışabilmelidir.
- Quantize model, sıkıştırılmamış modele kıyasla ölçülebilir hız/bellek kazancı sağlamalıdır.
- Asistan, örnek sorgu kümesine tutarlı ve doğru yanıtlar üretebilmelidir.

---

## Sonuç

Bu doküman ile projenin **amacı, kapsamı, paydaşları, fonksiyonel ve fonksiyonel olmayan gereksinimleri, kısıtları ve kabul kriterleri** netleştirilmiştir. Bir sonraki iş paketinde (Hafta 2) literatür taraması yapılacak ve bu gereksinimleri karşılayacak teknoloji yığını seçilecektir.

**Durum:** ✅ Tamamlandı.
