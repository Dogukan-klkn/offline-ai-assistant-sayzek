# Örnek Görüntüler (PoC)

Bu klasöre PoC demosunu çalıştırmak için birkaç örnek görüntü (insan, araç,
hayvan içeren termal veya normal görüntüler) ekleyin. Desteklenen formatlar:
`.jpg .jpeg .png .bmp .webp`.

Çalıştırma:
```bash
pip install ultralytics opencv-python
python poc/detect_demo.py
```

Anotasyonlu çıktılar `poc/outputs/` klasörüne kaydedilir.

> Not: Pretrained YOLO COCO sınıflarıyla gelir (person, car, dog ...). Projenin
> kendi sınıf şeması (insan, hayvan, araç, silah, teçhizat) Hafta 7'deki yeniden
> eğitimle kazanılacaktır. Bu demo yalnızca tespit hattının çalıştığını gösterir.
