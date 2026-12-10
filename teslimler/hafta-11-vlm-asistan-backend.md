# HAFTA 11 — VLM Asistanı ve Backend Geliştirme

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 11 (+ hafta 10'un görüntü iyileştirme modülü)
**Çıktı:** Çalışan backend servisi (FastAPI), kural motoru, yerel olay veritabanı, offline VLM asistanı
**Son güncelleme:** 2026-12-10 (Faz 5 notları)

---

## 1. Amaç

Hafta 9'da tespit ve takip bir komut satırı betiğiydi: videoyu işleyip dosya yazıyordu. Bu hafta hattın tamamı **sürekli çalışan bir servise** dönüştürüldü:

- canlı kaynaktan (video dosyası, kamera, RTSP) kare okur,
- isteğe bağlı olarak termal kareyi iyileştirir,
- tespit + takip yapar,
- kural motoruyla olay üretir ve hepsini **zaman damgasıyla yerel veritabanına** yazar,
- sonuçları WebSocket ile panele canlı aktarır,
- doğal dildeki soruları yanıtlar ("son 5 dakikada kaç araç geçti?", "görüntüde ne var?").

Sistemin hiçbir parçası çalışma anında internete çıkmaz.

---

## 2. Mimari

```
 kaynak ─► iyileştirme ─► YOLO ─► ByteTrack ─► kural motoru ─► SQLite
 (dosya,    (CLAHE +       tespit   kimlik        olay            olay/iz/tespit
  kamera,    medyan,                + sayım                       kayıtları
  RTSP)      ops.)                                    │
                                                      ├─► WebSocket ─► panel
                                                      └─► asistan ◄── soru
                                                            ├─ sayısal → SQL (kesin)
                                                            └─ görsel  → VLM (Ollama)
```

Backend katmanlara ayrıldı; her katman ayrı bir modüldür ve bağımlılık yönü tek taraflıdır (`api → services → modüller → config`). İş mantığı API uçlarında değil, servis katmanındadır.

| Modül | Görev |
|---|---|
| `config.py` | `configs/app.yaml` + `.env` okur, doğrular; hatalı ayarda Türkçe ileti verir |
| `enhance/` | Termal kare iyileştirme (varsayılan kapalı) |
| `detection/` | YOLO yükleme (`.pt` veya `.onnx`), çıkarım, gizli sınıf süzme |
| `tracking/` | Ultralytics BYTETracker sarmalayıcısı, sayım kuralı |
| `rules/` | Kural motoru: eşik, ROI, yoğunluk, öncelik |
| `db/` | SQLite katmanı (yazma + zaman pencereli sorgular) |
| `assistant/` | Soru ayrıştırıcı, yanıt yönlendirme, VLM istemcisi |
| `services/` | Çıkarım hattı (ayrı iş parçacığı), yayıncı, servis kurulumu |
| `api/` | REST ve WebSocket uçları |

**Takip hattı yeniden yazılmadı, aynı kurallar kullanıldı.** `tracking/track.py` değiştirilmedi. Backend aynı `configs/bytetrack.yaml` dosyasını ve aynı sayım kuralını kullanır: bir iz en az 10 karede görülünce sayılır, izin sınıfı iz boyunca en sık tahmin edilen sınıftır. Tespit ve takip ayrı katmanlardır; ByteTrack'e doğrudan tespit listesi verilir. Bu sayede ileride ONNX ya da başka bir dedektör takıldığında takip kodu değişmez.

### 2.1 Ayarlar

Model yolu, eşikler, kaynak, ilgi bölgeleri ve VLM gibi ayarların hiçbiri koda yazılmadı:

- Varsayılanlar `configs/app.yaml` dosyasındadır.
- Makineye özel değerler `.env` ile ezilir. Biçim `SAYZEK__<BÖLÜM>__<ANAHTAR>`; örneğin `SAYZEK__MODEL__PATH=models/son_model.onnx`.
- `.env.example` repoda durur; `.env` git'e girmez.

Son model diğer oturumdan geldiğinde yalnız bu satırın değişmesi yeterlidir (1024 çözünürlüklü modelde `SAYZEK__MODEL__IMGSZ=1024` de verilir).

### 2.2 Gizli sınıflar

Silah ve teçhizat model sınıf listesinde var, ancak bu sınıflar için eğitim verisi yok (karar kaydı, 2026-11). Bu iki sınıf **tespit katmanında süzülür**. Bu yüzden takip, kural motoru, veritabanı ve panel onları hiç görmez. Asistana bu sınıflarla ilgili bir soru gelirse "gelecek çalışma" açıklaması döner; VLM'e sorulmaz, böylece uydurma bir cevap üretilemez.

---

## 3. Görüntü İyileştirme (hafta 10 kapsamı)

Termal kareye iki adım uygulanır:

1. **Gürültü azaltma:** medyan filtre (3×3).
2. **CLAHE:** yerel kontrast iyileştirme; kontrast sınırı 2,0, 8×8 karo.

Sıra bilinçlidir: CLAHE önce uygulansaydı gürültüyü de güçlendirirdi. Gri termal karede işlem doğrudan gri düzeyde yapılır. Renk paletli bir karede yalnız parlaklık (LAB-L) kanalına uygulanır; renkler korunur.

**Varsayılan kapalıdır.** Panelden çalışma anında açılıp kapatılabilir. İyileştirmenin tespit doğruluğuna etkisi, sabit test setinde ayrı bir oturumda ölçülecek; bu ölçüm sonuçlanmadan açık tutulması önerilmez.

**Gürültü azaltma yöntemi kare başına maliyete göre seçildi** (1024×1024 termal kare, laptop CPU):

| İşlem | Süre (ms/kare) |
|---|:---:|
| CLAHE | 1,3 |
| Medyan 3×3 | 0,9 |
| Bilateral (d = 5) | 15,5 |

İlk sürümde bilateral filtre kullanıldı ve iyileştirme açıkken hat 13,5 FPS'e düştü (hedef ≥ 15). Medyan filtreye geçilince hat 27 FPS'te kaldı (Bölüm 7). Bilateral filtre kenarları daha iyi koruduğu için ayar dosyasında seçenek olarak duruyor.

---

## 4. Kural Motoru

Kural motoru her karenin izlerini değerlendirir ve zaman damgalı olay üretir. Yalnız **onaylı (sayılmış) izler** değerlendirilir; tek karelik titreşimler kural tetiklemez.

| Kural | Ne zaman | Seviye | Ayar |
|---|---|---|---|
| **Tespit** (sınıf eşiği) | Yeni onaylanan izin en yüksek güveni sınıf eşiğinin üstünde | bilgi | `class_thresholds` (0,40) |
| **Bölge ihlali** | İz merkezi bir ilgi bölgesine (ROI) **dışarıdan girdiğinde**, bir kez | ROI'ye göre | `rois` (çokgen, 0..1 koordinat, sınıf listesi) |
| **Yoğunluk** | Aynı anda görünen sınıf nesnesi eşiğe ulaştığında | uyarı | `density`, `cooldown_s` (30 sn) |
| **Öncelik** | Her karede | — | puan = sınıf ağırlığı × güven × (ROI içindeyse 1,5) |

İlgi bölgeleri normalize koordinatla tanımlanır; böylece kaynak çözünürlüğü değişse de bölge aynı kalır. Bölge ihlali, iz bölgede kaldığı sürece tekrarlanmaz; iz çıkıp yeniden girerse yeni olay üretilir. Yoğunluk uyarısı bekleme süresiyle sınırlanır. Öncelik listesi panelde "öncelikli hedefler" olarak gösterilir; hiçbir otomatik eylem tetiklemez, karar operatörde kalır.

---

## 5. Yerel Veritabanı

**Seçim: SQLite (WAL kipi).** DuckDB de değerlendirildi:

| | SQLite | DuckDB |
|---|---|---|
| Yazma deseni | Sık, küçük satır yazmalarına uygun | Toplu analitik yüklere uygun |
| Eşzamanlılık | WAL: hat yazarken API okuyabilir | Dosyayı tek süreç kilitler |
| Kurulum | Python standart kütüphanesinde | Ek paket |

Hat her karede küçük yazmalar yapıyor ve API aynı anda okuyor. Bu yük SQLite'a uyuyor; DuckDB bağımlılıklardan çıkarıldı.

| Tablo | İçerik |
|---|---|
| `sessions` | Her hat çalıştırması: kaynak, model, iyileştirme durumu, başlangıç/bitiş |
| `tracks` | Sayılmış izler: sınıf, ilk/son görülme, kare sayısı, en yüksek güven |
| `detections` | Kare bazında kutular (yalnız sayılmış izler) |
| `events` | Kural motoru olayları (audit log) |

Zamanlar Unix saniyesi olarak tutulur. "Son 5 dakikada kaç araç geçti?" sorusu şu anlama gelir: **son 5 dakika içinde görülmüş benzersiz (sayılmış) araç izi sayısı.** Sorgu tek bir indeksli `COUNT` işlemidir ve 1–20 ms sürer. Yazmalar saniyede bir commit'lenir. Veritabanı dosyası (`backend/var/sayzek.db`) git'e girmez.

---

## 6. VLM Asistanı

### 6.1 Sorunun yönlendirilmesi

Temel ilke: **sayısal sorular VLM'e gitmez.** Küçük görüntü-dil modelleri nesne saymada güvenilir değildir; aynı soruya farklı sayı verebilirler. Bu yüzden soru önce Türkçe, kural tabanlı bir ayrıştırıcıdan geçer:

| Soru türü | Örnek | Cevabın kaynağı |
|---|---|---|
| Sayım | "Son 5 dakikada kaç araç geçti?", "Şu an kaç insan var?", "Toplam kaç hayvan sayıldı?" | Veritabanı / anlık iz listesi (kesin) |
| Olay | "Son 10 dakikadaki uyarılar neler?" | Veritabanı |
| Gizli sınıf | "Kadrajda silah var mı?" | Sabit açıklama (gelecek çalışma) |
| Betimleme | "Görüntüde ne görüyorsun?" | VLM: son kare + o anki tespit verisi |

Ayrıştırıcı sınıf eş anlamlılarını (kişi, yaya, geyik, domuz, araba, kamyon…), zaman ifadelerini (son N saniye/dakika/saat, "yarım saat", "şu an") ve Türkçe büyük/küçük harf ile çekim eklerini tanır ("son 5 dakikada", "SON 30 SANİYEDE"). Kural tabanlı olması bilinçli bir tercihtir: aynı soru her zaman aynı sorguya dönüşür ve sonuç denetlenebilir.

Betimleme sorularında VLM'e kare ile birlikte tespit sisteminin verisi de bağlam olarak verilir: sınıf sayıları, izlerin konumları (sol-üst, orta… gibi), son olaylar. Model sayıları kendisi tahmin etmez; bu veriyi kullanır.

### 6.2 Model seçimi (ölçümle)

Kısıt: YOLO ve VLM aynı 4 GB'lık GPU'yu paylaşıyor, tespit + takip ≥ 15 FPS korunmalı. Çalıştırma motoru olarak **Ollama** seçildi. Ollama yerel (localhost) bir sunucudur ve GGUF Q4 quantize modelleri çalıştırır. Modeli GPU'ya ya da CPU'ya yükleyebilir ve kullanılmadığında bellekten atabilir. Model bir kez `ollama pull` ile indirilir; sonrasında internet gerekmez.

**Ölçüm düzeni:** RTX 3050 Laptop (4 GB), prizde, performans modu. Arka planda video 276 üzerinde sürekli YOLO + ByteTrack (imgsz 640, FP16) çalışırken VLM'e termal kare ve Türkçe betimleme sorusu gönderildi. VRAM, `nvidia-smi`'nin toplam değeridir.

| Seçenek | VRAM (toplam) | Takip FPS, VLM yanıtlarken | İlk yanıt | Sonraki yanıt | Türkçe |
|---|:---:|:---:|:---:|:---:|---|
| Yalnız YOLO + takip | 163 MiB | **51,6** | — | — | — |
| **Qwen3-VL 2B Instruct, GPU** | 2.872 MiB | **37,4** | 16,2 sn | **3,4 sn** | Akıcı |
| Qwen3-VL 2B Instruct, CPU | 163 MiB | 30,5 | 54,4 sn | 17,6 sn | Akıcı |
| Moondream 2, GPU | 2.330 MiB | 40,4 | 42,0 sn | 4,6 sn | Anlamsız metin ("köşünüsünü…") |
| Moondream 2, CPU | 163 MiB | 34,2 | 16,8 sn | 16,3 sn | Anlamsız metin |

**Karar: Qwen3-VL 2B Instruct, GPU'da, yanıttan sonra 5 dk bellekte kalır** (`keep_alive: 5m`).

- Model ve YOLO birlikte 2,9 GB VRAM kullanır; 4 GB'a sığar.
- Model yanıt üretirken bile takip 37 FPS'in üstünde kalır. Model yüklü ama boştayken takip 45 FPS'tir.
- İlk soru modeli belleğe yükler (~16 sn). Sonraki sorular 2–4 sn sürer.
- CPU seçeneği de 15 FPS hedefini korur, ama yanıt 5 kat yavaştır. Bu kip ayar dosyasında tek satırla açılır (`num_gpu: 0`).
- Moondream yalnız İngilizce eğitildiği için elendi.

**Ölçüm sırasında görülen iki tuzak:**

1. **Düşünme kipi.** Ollama'daki varsayılan `qwen3-vl:2b` etiketi "düşünme" (thinking) kipli sürümdür. Her soruda ~3.000 token iç düşünce üretti; 89 sn sürdü ve cevap boş döndü. `think: false` parametresi bu etikette işe yaramadı. Bu yüzden düşünme kipi olmayan **`qwen3-vl:2b-instruct`** etiketi kullanılıyor.
2. **Pil ve güç planı.** Laptop pildeyken ve "sessiz" güç planındayken model CPU'ya düşmüş gibi yavaşladı: tespit 163 ms/kare, JPEG kodlama 85 ms. Prizde ve performans modunda aynı işlemler 16 ms ve 13 ms sürdü. Bu tablodaki ve Bölüm 7'deki tüm sayılar prizde ve performans modunda ölçüldü; **demo da bu koşulda yapılmalıdır.**

### 6.3 Talimat (prompt) ayarı

İlk sistem talimatı uzundu ve küçük model talimattaki cümleleri yanıtına kopyaladı ("termal görüntüde sıcak nesneler açık renkli görünür…"). Talimat 4 kısa cümleye indirildi, yanıtlar kısaldı ve süre 10 sn'den 1–3 sn'ye düştü. Bağlamdaki güven değerleri de çıkarıldı: model yanıtı "güven 0,11 düşük, doğrulanamaz" yorumuna kaydırıyordu. Uzun ve kendini tekrar eden yanıtlara karşı da yanıt uzunluğu 200 token ile sınırlandı ve tekrar cezası (`repeat_penalty 1,15`) eklendi.

### 6.4 Örnek yanıtlar (video 276, uçtan uca deneme)

| Soru | Kaynak | Süre | Yanıt |
|---|---|:---:|---|
| Son 1 dakikada kaç hayvan görüldü? | veritabanı | 0,02 sn | Son 1 dakika içinde 30 hayvan görüldü (benzersiz nesne). |
| Toplam kaç insan sayıldı? | veritabanı | 0,001 sn | Bu oturumda toplam 3 insan sayıldı (benzersiz nesne). |
| Son uyarılar neler? | veritabanı | 0,002 sn | Toplam 59 olay (3 bölge ihlali, 56 tespit). Son olaylar: … |
| Kadrajda silah var mı? | sistem | 0 sn | Silah ve teçhizat sınıfları bu sürümde etkin değil … (gelecek çalışma). |
| Görüntüde ne görüyorsun? | VLM | 2,6 sn | Görüntüde bir orman görülüyor. Ormanın üzerinde birkaç yapraklık nesne var. |

Sayımlardaki fazlalık (ör. 1 dakikada 30 hayvan, toplam 3 insan) asistandan değil, tespit ve takipten gelir:

- **Fazla sayım:** Hafta 9'da da görüldüğü gibi, uzun örtülmelerde aynı hayvan yeni bir ID alabiliyor. Video 276'da gerçekte 40 domuz varken takipçi 55 iz saymıştı.
- **"İnsan" sayımları:** Video 276'nın etiketlerinde yalnız yaban domuzu vardır, insan yoktur. İnsan sayımları, eski modelin sıcak noktaları insan sanmasından kaynaklanıyor.

Asistan, veritabanındaki kaydı doğru ve tutarlı aktarıyor. Sayımın kalitesi takip tarafına bağlıdır. Son model ve yeni ByteTrack eşiğiyle (`new_track_thresh` 0,60) video 276'da sayım 40 gerçek / 47 takibe indi (Hafta 9, Bölüm 5). BoT-SORT + kamera hareketi telafisi denenmedi, gelecek çalışma olarak kaldı.

**VLM'in sınırı:** 2 milyar parametreli model termal görüntüde genel sahneyi (orman, açıklık, yol yok) tarif edebiliyor, ancak ayrıntıda zayıf. Bir denemede sahnede olmayan "göl ve dalga" betimledi. Bu yüzden VLM yalnız betimleme için kullanılıyor; karar için gereken sayısal bilgi her zaman veritabanından geliyor. Daha büyük bir model (Qwen3-VL 4B) 4 GB'a YOLO ile birlikte sığmıyor; ancak CPU'ya kısmi aktarımla ve daha yavaş yanıtla denenebilir.

---

## 7. Performans (uçtan uca, gerçek model)

> **Not (Faz 5):** Bu bölüm eski modelle ölçüldü. Son modelle (`v3_v8s_1024_s0`, imgsz 1024) tekrarlanan ölçüm Hafta 10, Bölüm 5.2'dedir: gerçek zamanlı oynatmada 29,8 FPS, kapasite ~35 FPS (`.pt` FP16), ONNX FP16 ile 30,0 / 36,4 FPS.

Koşullar: tespit modeli `models/best.pt` (eski laptop modeli, imgsz 640, FP16); video 276 (1024×1024 termal), kare 2500'den başlayarak; RTX 3050 Laptop, prizde. Ölçüm, çalışan sunucuya WebSocket ile bağlanılarak yapıldı.

| Durum | Gerçekleşen FPS | Kare başına işlem | Kapasite* |
|---|:---:|:---:|:---:|
| Gerçek zamanlı oynatma, iyileştirme kapalı | 29,8 (video 29,97) | 22 ms | — |
| Gerçek zamanlı oynatma, iyileştirme açık | 27,3 (en düşük 19,4) | 37 ms | — |
| VLM yanıt üretirken | 30,2 | 26 ms | — |
| Hız sınırı kapalı, iyileştirme kapalı | **49,6** | 18,5 ms | ~50 FPS |
| Hız sınırı kapalı, iyileştirme açık | **36,6** | 27,9 ms | ~37 FPS |

\* Kapasite: video kaynağın hızında oynatılmadan, olabildiğince hızlı işlendiğinde ulaşılan hız.

Toplam VRAM (YOLO + VLM yüklü): 2.878 MiB. **Tüm durumlarda hedef (≥ 15 FPS) korunuyor.** Panele kare akışı 13–15 kare/sn'dir; çıkarım bundan bağımsız olarak tam hızda sürer.

**Hızlandırma için yapılan üç değişiklik:**

- **JPEG kodlaması ayrı iş parçacığına alındı.** Panel karesi döngüyü beklemiyor; OpenCV kodlama sırasında Python kilidini (GIL) bırakıyor.
- **OpenCV çok çekirdekli çalıştırıldı.** Ultralytics, içe aktarılırken (eğitimdeki veri yükleyici yüzünden) OpenCV'yi tek iş parçacığına düşürüyor. Hat başlarken bu geri açıldı; JPEG ve CLAHE 1,6–3 kat hızlandı.
- **FPS ölçümü düzeltildi.** İlk sürümdeki FPS göstergesi yalnız tespit + takip süresini ölçüyordu ve 35 FPS gösterirken video gerçekte 22 kare/sn ilerliyordu. Artık gösterge gerçekleşen kare hızını gösteriyor; kare başına işlem süresi ayrıca raporlanıyor.

---

## 8. API

| Uç | Görev |
|---|---|
| `GET /api/health` | Servis, model dosyası, VLM (Ollama) ve hat durumu |
| `GET /api/config` | Görünür sınıflar, ilgi bölgeleri, varsayılan kaynak |
| `POST /api/pipeline/start` · `stop` · `GET status` | Hattı başlat/durdur/durum |
| `PUT /api/pipeline/enhance` | İyileştirmeyi aç/kapat |
| `GET /api/stats/counts?minutes=` | Zaman penceresinde benzersiz nesne sayısı |
| `GET /api/stats/timeseries` | Zaman dilimi başına benzersiz nesne (grafik) |
| `GET /api/events` | Son olaylar |
| `POST /api/assistant/query` | Doğal dil soru |
| `WS /api/live` | Canlı akış: JSON üst veri (normalize kutular, sayımlar, olaylar) + JPEG kare |

Etkileşimli API belgeleri sunucu çalışırken `/docs` adresindedir. Hatalar Türkçe ve yönlendiricidir; örneğin:

- "Model dosyası bulunamadı: …/models/best.pt — Eğitilmiş ağırlığı bu yola koyun ya da .env içinde SAYZEK__MODEL__PATH ile başka bir yol verin."
- "VLM modeli bulunamadı: ollama pull qwen3-vl:2b-instruct ile indirin."

VLM kapalıyken de hat, sayımlar ve sayısal sorular çalışmaya devam eder.

---

## 9. Testler

`backend/tests` altında 30 pytest testi vardır; `cd backend; python -m pytest` ile çalışır.

- **Birim:** ayar doğrulama ve `.env` ezme; iyileştirmenin kapalıyken kareyi değiştirmemesi; Türkçe ayrıştırıcı (9 örnek soru); ByteTrack kimlik sürekliliği ve sayım; kural motoru (bölgeye her girişte bir olay, yoğunluk bekleme süresi, öncelik sırası); zaman pencereli veritabanı sorguları.
- **Uçtan uca (GPU ve ağırlık dosyası gerekmez):** Sentetik videoda parlak lekeleri bulan sahte bir dedektörle hat API üzerinden başlatılır. Sınanan noktalar:
  - sayımlar, olaylar ve zaman serisi;
  - sayısal sorunun VLM'e **gitmediği**;
  - betimleme sorusunun VLM'e tespit bağlamıyla gittiği;
  - WebSocket'ten JPEG ve normalize kutuların geldiği;
  - hatalı kaynakta anlaşılır hata dönmesi.
- **Gerçek model:** ayardaki model (son sürümde `models/v3_v8s_1024_s0.pt`) ve video 276 yerelde varsa, 40 karede onaylı iz oluştuğu sınanır; dosyalar yoksa test atlanır.
- **Kapalı ağ güvencesi:** Tüm API testleri, localhost dışına açılan her soket bağlantısını hataya çeviren bir fikstürle çalışır. Testlerin geçmesi, uygulamanın (Ultralytics dahil) çalışma anında dış ağa bağlanmaya çalışmadığını gösterir. Ultralytics'in çevrimiçi denetimleri ve otomatik paket kurulumu ayrıca kapatıldı (`YOLO_OFFLINE`, `YOLO_AUTOINSTALL`).

---

## 10. Bilinen Sınırlılıklar

- **Sayım takipçinin ID kopmasına duyarlı.** Aynı hayvan uzun örtülmeden sonra yeni ID alırsa iki kez sayılır (hafta 9, son ayarla: 40 gerçek / 47 sayım; ilk ayarla 55).
- **Olay sınıfı iz boyunca değişebilir.** Olay anındaki sınıf kaydedilir. Bir iz ilk karelerde "insan" oylanıp sonra "hayvan"a dönerse, ilk anda üretilmiş "insan bölge ihlali" olayı kayıtta kalır.
- **VLM ayrıntıda güvenilir değil.** Betimleme destek amaçlıdır; sayı ve karar verisi veritabanından gelir.
- **Bu haftanın ölçümleri eski laptop modeliyle yapıldı** (`best.pt`, imgsz 640). Son model (`v3_v8s_1024_s0.pt`, imgsz 1024) Faz 5'te ayar dosyasından takıldı; onunla tekrarlanan uçtan uca hız ölçümü Hafta 10 belgesindedir. Bölüm 6–7'deki sayılar eski modele aittir.

---

## 11. Sonraki Adım (Hafta 12)

React karar destek paneli bu servise bağlanacak; kapalı ağda (internet bağlantısı kesik) uçtan uca deneme yapılacak.
