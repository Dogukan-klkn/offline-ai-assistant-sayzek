# HAFTA 12 — Web Panel ve Uçtan Uca Entegrasyon

**Proje:** Kapalı Ağda Çalışabilen Yapay Zekâ Destekli Görüntü Asistanı (Sayzek Bitirme Projesi)
**İş Paketi No:** 12
**Çıktı:** React karar destek paneli, uçtan uca çalışan sistem, kapalı ağ testi
**Son güncelleme:** 2026-12-10

---

## 1. Amaç

Hafta 11'de backend servisi (tespit, takip, kural motoru, veritabanı, asistan) tamamlandı. Bu hafta bu servisin üstüne operatörün kullanacağı **karar destek paneli** kuruldu ve tüm modüller birlikte, internet bağlantısı kesik bir makinede denendi.

---

## 2. Panel

Tek sayfalık bir React (Vite) uygulamasıdır. Derlenmiş hâli (`frontend/dist`) backend tarafından sunulur; bu yüzden sistem tek komutla açılır (`python backend/run.py`) ve ayrıca bir web sunucusu gerekmez.

```
┌──────────────────────────────────────────────────────┬────────────────────────┐
│ kaynak [..................]  Başlat/Durdur  [x] iyileştirme   ● akış ● model ● VLM │
├──────────────────────────────────────────────────────┼────────────────────────┤
│                                                      │ insan │ hayvan │ araç  │
│        CANLI VİDEO                                   │ şu an / oturum toplamı │
│        ID'li kutular + ilgi bölgesi                  ├────────────────────────┤
│                                                      │ Öncelikli hedefler     │
│                                                      ├────────────────────────┤
│                                                      │ Asistan (soru kutusu)  │
├──────────────────────────────────────────────────────┼────────────────────────┤
│ Zaman serisi (son 10 dk)                             │ Uyarılar               │
└──────────────────────────────────────────────────────┴────────────────────────┘
```

| Bileşen | İçerik | Veri kaynağı |
|---|---|---|
| Canlı video | Kare, ID'li kutular (sınıf rengiyle), ilgi bölgesi çokgeni, gerçekleşen FPS. Henüz sayılmamış izler kesikli ve soluk çizilir | WebSocket `/api/live` |
| Sayım kartları | Sınıf başına "şu an kadrajda" ve "oturum toplamı (benzersiz)" | WebSocket |
| Öncelikli hedefler | Öncelik puanına göre ilk 5 iz; ROI içindeyse bölge adı | WebSocket (kural motoru) |
| Uyarılar | Zaman, tür (tespit / bölge ihlali / yoğunluk), ileti; seviyeye göre renkli kenar | WebSocket + `/api/events` |
| Zaman serisi | Son 10 dakikada 10 sn'lik dilimlerde görülen benzersiz nesne sayısı, sınıf bazında | `/api/stats/timeseries` (5 sn'de bir) |
| Asistan | Soru kutusu, örnek soru düğmeleri, yanıt geçmişi. Her yanıtta kaynak etiketi (**veritabanı** / **VLM** / sistem) ve süre | `/api/assistant/query` |
| Durum çubuğu | Akış bağlantısı, model dosyası, VLM hazır mı; hatalar Türkçe | `/api/health` |

**Tasarım kararları:**

- **Kutuları panel çiziyor.** Sunucu ham JPEG kare ile normalize (0..1) koordinatları ayrı gönderir. Böylece sunucu kare üzerine yazı çizmek zorunda kalmaz (Ultralytics'in yazı tipi indirme girişimi de olmaz) ve panel boyutu değişse de kutular doğru yerde kalır.
- **Yanıtın kaynağı her zaman görünür.** Operatör, bir sayının veritabanından mı (kesin) yoksa VLM'den mi (betimleme) geldiğini etiketten görür.
- **Gizli sınıflar yok.** Panel, sınıf listesini `/api/config`'ten alır. Silah ve teçhizat backend'de süzüldüğü için hiçbir kartta, grafikte veya uyarıda görünmez.
- **Kapalı ağ uyumu.** Dış font, CDN ya da harici kaynak kullanılmaz. Grafik kütüphanesi (recharts) derleme sırasında pakete gömülür.
- **Kopmaya dayanıklılık.** WebSocket koparsa panel 2 sn'de bir yeniden bağlanır. Yavaş bir istemci eski kareleri biriktirmez; yalnız en son kareyi alır.

---

## 3. Uçtan Uca Deneme

**Düzen:** Tespit modeli `models/best.pt` (eski laptop modeli; son modelle ölçümler için bkz. Bölüm 5); video BAMBI 276 (yaban domuzu, 1024×1024 termal), kare 2500'den başlayarak; VLM Qwen3-VL 2B Instruct (Ollama); RTX 3050 Laptop (4 GB), prizde, performans modu.

**Akış:** Sunucu başlatıldı. Panelden hat çalıştırıldı, iyileştirme açılıp kapatıldı, asistana sayısal, olay, betimleme ve gizli sınıf soruları soruldu, hat durduruldu. Aynı akış bir betikle WebSocket ve REST üzerinden de ölçüldü (sayılar hafta 11, Bölüm 7).

| Kontrol | Sonuç |
|---|---|
| Panel açılıyor, akış bağlanıyor | Evet; ID'li kutular, ROI ve FPS görünüyor |
| Sayım kartları ve öncelik listesi canlı güncelleniyor | Evet (ör. "şu an 9 hayvan", öncelik puanları 0,35–0,39) |
| Uyarılar listeye düşüyor | Evet: yeni tespit, Bölge A ihlali |
| Zaman serisi doluyor | Evet; veritabanından, 5 sn'de bir yenileniyor |
| Sayısal soru → veritabanı | 0,02 sn'nin altında, VLM çağrılmadan |
| Betimleme sorusu → VLM | 2,6–3,2 sn |
| Silah sorusu | "Gelecek çalışma" açıklaması, VLM çağrılmadan |
| Hız (gerçek zamanlı oynatma) | ~30 FPS (video hızı); iyileştirme açık ~27 FPS; VLM yanıtlarken 30 FPS |
| VRAM (YOLO + VLM) | 2,9 GB / 4 GB |


---

## 4. Kapalı Ağ (İnternetsiz) Testi

Sistemin internete ihtiyaç duymadığı iki yoldan gösterildi.

**1. Otomatik test.** Backend'in API testleri, localhost dışına açılan **her** soket bağlantısını hataya çeviren bir fikstürle çalışır. Hattın başlatılması, tespit, takip, veritabanı, asistan ve WebSocket bu kısıtla sınanır ve 30/30 test geçer. Ultralytics'in çevrimiçi denetimleri (`YOLO_OFFLINE`) ve otomatik paket kurulumu (`YOLO_AUTOINSTALL`) uygulama açılışında kapatılır.

**2. Ağ bağlantısı kesik makinede demo (2026-12-04/05 gecesi).** Laptop uçak moduna alındı ve dış ağa erişim olmadığı doğrulandı. Ardından sistem baştan başlatıldı ve panelden kullanıldı:

| Adım | Sonuç |
|---|---|
| Dış ağ erişimi (`Test-NetConnection 8.8.8.8 -Port 443`) | `PingSucceeded: False`, `TcpTestSucceeded: False` |
| `python backend/run.py` → panel (http://127.0.0.1:8000) | Açıldı; akış, model ve VLM göstergeleri yeşil |
| Hat başlatıldı (video 276) | Kutular, ID'ler ve Bölge A çizildi; 30 FPS; anlık 9 hayvan |
| Görüntü iyileştirme açık oturum | Çalıştı (oturum 14) |
| Sayısal sorular ("Şu an kaç hayvan var?", "Son uyarılar neler?") | Veritabanından anında (0,0 sn); ör. "Şu an kadrajda 9 hayvan görünüyor." |
| Betimleme sorusu (VLM, yerel Ollama) | Yanıt döndü; Ollama kaydında 00:00:19'da başarılı istek, 14,1 sn (ilk soru, modelin belleğe yüklenmesi dahil) |

Demo 23:52–00:05 arasında, dört ayrı hat oturumuyla yapıldı (veritabanındaki `sessions` kaydı).

![Ağ erişimi kapalı: Test-NetConnection başarısız](gorseller/hafta-12-ag-kapali.png)

![Panel: son model (v3_v8s_1024_s0, imgsz 1024), video 276, 8 yaban domuzu ID'li ve Bölge A içinde takip ediliyor, ~30 FPS; asistan "Şu an kadrajda 9 hayvan görünüyor." ve "Son 1 dakika içinde 10 hayvan görüldü" yanıtlarını veritabanından veriyor](gorseller/hafta-12-panel.png)

Gerekenlerin tamamı yerelde durur: Python paketleri, derlenmiş panel (`frontend/dist`), tespit modeli (`models/`), VLM ağırlıkları (Ollama'nın yerel deposu), test videosu. Başka bir kapalı ağ makinesine kurulum adımları README'dedir.

---

## 5. Bilinen Sınırlılıklar

- **Ölçümler eski modelle yapıldı.** Bu belgedeki deneme ve demo eski laptop modeliyle (`best.pt`, imgsz 640) yapıldı. Faz 5'te son model (`models/v3_v8s_1024_s0.pt`, imgsz 1024) `configs/app.yaml` üzerinden takıldı; kod değişmedi. Son modelle uçtan uca hız: gerçek zamanlı 29,8 FPS, kapasite ~35 FPS; ONNX FP16 ile 30,0 / 36,4 FPS (Hafta 10, Bölüm 5.2). Sayım kalitesi için güncel takip sonuçları Hafta 9'dadır.
- **Sayımlar takipçinin ID kopmasına duyarlı.** Ayrıntı: hafta 9 ve hafta 11, Bölüm 10.
- **Olaylar oturumlar arası birikir.** Panelin uyarı listesi ve asistanın "son uyarılar" yanıtı, zaman penceresi verilmezse tüm kayıtlı oturumların olaylarını sayar (demoda "Toplam 298 olay"). Sayım kartları ise yalnız çalışan oturumu gösterir. Belirli bir aralık için soru zaman ifadesiyle sorulmalı ("son 10 dakikadaki uyarılar").
- **ROI düzenleme.** İlgi bölgeleri ayar dosyasından okunur; panelden çizilerek değiştirilemez.

---

## 6. Sonuç

İş planındaki uçtan uca zincirin (veri girişi → iyileştirme → tespit → takip → kural motoru → veritabanı → asistan → panel) tamamı çalışır durumdadır. Sistem tek komutla açılır, internet olmadan çalışır ve 4 GB'lık laptop GPU'sunda tespit ile VLM'i birlikte taşıyarak 15 FPS hedefinin üstünde kalır. Son tespit modeli de takılıp ölçüldü (Hafta 10); kalan iş tez yazımıdır.
