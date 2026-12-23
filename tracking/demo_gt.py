"""
Canlı demo klipleri için kare kare gerçek etiket dosyaları (panelde doğruluk ölçümü).

Her klibin yanına <klip>.gt.json yazar. Backend bu dosyayı bulursa her karede
panelde görünen kutuları gerçek etiketlerle karşılaştırır (bkz. backend/app/services/groundtruth.py).

Klipler (data/demo/, git dışında) ve kaynakları — hepsi TEST setinden, eğitimde görülmedi:
    276_domuz.mp4     BAMBI test videosu 276, kare 2500'den 3000 kare
    55_geyik_kar.mp4  BAMBI test videosu 55, kare 4400'den 2600 kare
    hituav_insan.mp4  HIT-UAV test görüntüleri (gece, 100–110 m, tepeden), her görüntü 25 kare
    hituav_arac.mp4   HIT-UAV test görüntüleri (otopark/yol, 60–90 m), her görüntü 25 kare

BAMBI etiketleri hafta 9 takip değerlendirmesiyle (tracking/eval_mot.py) aynı kurallarla
hazırlanır: anahtar kareler arası enterpolasyon; Human -> insan, diğer türler -> hayvan;
'Unknown' ve siyah lens kenarına düşen kutular "yok sayma" bölgesidir. 'No-animal'
(etiketçinin "hayvan değil" dediği sıcak cisim) etiket sayılmaz; model orada kutu verirse
yanlış alarmdır. Bu kutular panelde gösterilebilsin diye ayrıca yazılır ("n"). BAMBI videoları
bölüm bölüm etiketlidir: hiçbir izin olmadığı kareler "etiketsiz" (null) yazılır ve
ölçülmez; yoksa etiketsiz bölümdeki gerçek hayvanlar yanlış alarm sayılırdı.

JSON biçimi (koordinatlar kareye göre 0..1, x1 y1 x2 y2):
    {"source": ..., "frames": [null | {"g": [[sınıf, x1, y1, x2, y2], ...], "i": [[x1, y1, x2, y2], ...],
                                        "n": [[x1, y1, x2, y2], ...]}, ...]}
    g: gerçek nesneler, i: yok sayma bölgeleri, n: "hayvan değil" işaretli cisimler (yalnız gösterim)
    frames[k] = klibin k. karesi.

Kullanım (repo kökünden):
    python tracking/demo_gt.py            # dört klibin etiket dosyası
    python tracking/demo_gt.py --clips    # klipleri de yeniden üret (yaklaşık 10 dk)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tracking"))
sys.path.insert(0, str(ROOT / "training"))
from eval_mot import annotated_frames, clip_box, load_gt  # noqa: E402
from bambi_mot import Tracks, classify  # noqa: E402

DEMO = ROOT / "data" / "demo"
VIDEOS = ROOT / "data" / "raw" / "bambi-full" / "test_videos"
ANN = ROOT / "data" / "raw" / "bambi-full" / "annotations"
HIT = ROOT / "data" / "processed" / "test"
SIZE = 1024                      # BAMBI termal yarı
REPEAT, HIT_FPS = 25, 10         # HIT-UAV: her görüntü 25 kare, 10 fps (2,5 sn)
HIT_NAMES = {0: "insan", 2: "arac"}

BAMBI_CLIPS = {"276_domuz": ("276", 2500, 3000), "55_geyik_kar": ("55", 4400, 2600)}
HIT_CLIPS = {"hituav_insan": ["1_100_90", "1_100_80", "1_110_80", "1_100_60"],
             "hituav_arac": ["0_80_40", "1_90_80", "1_90_50", "0_60_30"]}

CLS = {"person": "insan", "animal": "hayvan"}


def r4(v: float) -> float:
    return round(v, 4)


def bambi_gt(vid: str, start: int, n: int) -> list:
    video = VIDEOS / f"{vid}_matched_processed.mp4"
    gt_path = ANN / f"{vid}_gt.txt"
    frames = range(start, start + n)
    labelled = set(annotated_frames(Tracks(gt_path), start, start + n - 1))
    gt, ignore, tracks, _ = load_gt(gt_path, frames, SIZE, video)
    out = []
    for f in frames:
        if f not in labelled:
            out.append(None)
            continue
        _, boxes, classes = gt.get(f, ([], [], []))
        g = [[CLS[c], r4(x / SIZE), r4(y / SIZE), r4((x + w) / SIZE), r4((y + h) / SIZE)]
             for (x, y, w, h), c in zip(boxes, classes)]
        i = [[r4(x / SIZE), r4(y / SIZE), r4((x + w) / SIZE), r4((y + h) / SIZE)]
             for x, y, w, h in ignore.get(f, [])]
        neg = [clip_box(b, SIZE) for _, b, sp in tracks.tracks_at(f) if classify(sp) == "drop_box"]
        n_ = [[r4(x / SIZE), r4(y / SIZE), r4((x + w) / SIZE), r4((y + h) / SIZE)]
              for x, y, w, h in (b for b in neg if b is not None)]
        out.append({"g": g, "i": i, "n": n_})
    return out


def hit_images(sessions: list[str]) -> list[Path]:
    return [p for s in sessions for p in sorted((HIT / "images").glob(f"hit-uav__{s}_*.jpg"))]


def hit_gt(sessions: list[str]) -> list:
    out = []
    for img in hit_images(sessions):
        g = []
        for line in (HIT / "labels" / f"{img.stem}.txt").read_text().split("\n"):
            if not line.strip():
                continue
            c, x, y, w, h = line.split()
            if int(c) in HIT_NAMES:
                x, y, w, h = map(float, (x, y, w, h))
                g.append([HIT_NAMES[int(c)], r4(x - w / 2), r4(y - h / 2), r4(x + w / 2), r4(y + h / 2)])
        out.extend({"g": g, "i": [], "n": []} for _ in range(REPEAT))
    return out


def build_clips() -> None:
    import cv2
    DEMO.mkdir(parents=True, exist_ok=True)
    for name, (vid, start, n) in BAMBI_CLIPS.items():
        cap = cv2.VideoCapture(str(VIDEOS / f"{vid}_matched_processed.mp4"))
        fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        out = cv2.VideoWriter(str(DEMO / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _ in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            out.write(fr)
        out.release()
        print("klip", name)
    for name, sessions in HIT_CLIPS.items():
        out = cv2.VideoWriter(str(DEMO / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), HIT_FPS, (640, 512))
        for img in hit_images(sessions):
            fr = cv2.imread(str(img))
            for _ in range(REPEAT):
                out.write(fr)
        out.release()
        print("klip", name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", action="store_true", help="klipleri de yeniden üret")
    args = ap.parse_args()
    if args.clips:
        build_clips()
    jobs = {k: (lambda v=v: bambi_gt(*v)) for k, v in BAMBI_CLIPS.items()}
    jobs.update({k: (lambda v=v: hit_gt(v)) for k, v in HIT_CLIPS.items()})
    for name, fn in jobs.items():
        frames = fn()
        src = f"data/demo/{name}.mp4"
        (DEMO / f"{name}.gt.json").write_text(json.dumps({"source": src, "frames": frames}), encoding="utf-8")
        lab = [f for f in frames if f is not None]
        print(f"{name}: {len(frames)} kare, {len(lab)} etiketli, {sum(len(f['g']) for f in lab)} kutu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
