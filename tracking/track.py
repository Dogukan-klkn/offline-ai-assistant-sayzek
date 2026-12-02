"""
HAFTA 9 — Çoklu nesne takibi: YOLO tespiti + ByteTrack.

Bir videodaki her nesneye KALICI bir kimlik (ID) verir ve yörüngesini çıkarır.
Tespit modeli değişmez; herhangi bir eğitilmiş ağırlık (--weights) kullanılabilir.

ÇIKTILAR (runs/track/<name>/):
    <video>_takip.mp4    ID'li kutular, iz çizgileri ve sayaçlar çizilmiş video
    <video>_mot.txt      MOT formatında takip sonucu (eval_mot.py bunu okur):
                         kare, id, x, y, w, h, skor, sınıf, -1, -1
                         (kare numarası 0'dan başlar; BAMBI gt.txt ile aynı)
    <video>_ozet.json    sınıf bazında benzersiz nesne sayısı, iz uzunlukları,
                         işlenen kare aralığı, hız (FPS)

SAYIM: Bir iz en az --min-len karede görüldüyse sayılır (tek karelik titreşimler
sayıma girmez). Bir izin sınıfı, izin karelerindeki en sık sınıftır.

BAMBI videoları (2048x1024) sol yarı termal + sağ yarı RGB içerir; --crop auto
genişlik = 2 x yükseklik ise sol (termal) yarıyı otomatik kırpar.

Kullanım (repo kökünden):
    python tracking/track.py --source video.mp4 --device 0
    python tracking/track.py --weights runs/detect/fixed_v8s/weights/best.pt \\
        --source data/raw/bambi-full/test_videos/55_matched_processed.mp4 --device 0
    python tracking/track.py --source 0                 # kamera (canlı)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]

# Sınıf adı -> çizim rengi (BGR)
COLORS = {"insan": (60, 60, 255), "hayvan": (60, 220, 60), "arac": (255, 160, 40)}
DEFAULT_COLOR = (200, 200, 200)
# Aktif sınıflar (silah/teçhizat modelde kayıtlı ama eğitilmedi -> sayaçta gösterilmez;
# yine de tespit edilirse sayaçta görünür)
ACTIVE = ("insan", "hayvan", "arac")


def to_h264(src: Path, dst: Path) -> bool:
    """OpenCV'nin mp4v çıktısını her oynatıcıda açılan H.264'e çevirir."""
    import subprocess
    try:
        import imageio_ffmpeg
    except ImportError:
        return False
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "fast",
           "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0 and dst.exists()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="YOLO + ByteTrack çoklu nesne takibi")
    ap.add_argument("--weights", default="models/best.pt", help="Tespit modeli (.pt / .onnx)")
    ap.add_argument("--source", required=True, help="Video dosyası veya kamera numarası (0)")
    ap.add_argument("--tracker", default="configs/bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.10,
                    help="Tespit eşiği; ByteTrack'in 2. turu için düşük tutulur")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU eşiği")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="0 = GPU, cpu = işlemci")
    ap.add_argument("--crop", choices=("auto", "none", "left"), default="auto",
                    help="auto: 2:1 BAMBI videosunda sol (termal) yarıyı al")
    ap.add_argument("--start", type=int, default=0, help="İlk kare (0'dan)")
    ap.add_argument("--end", type=int, default=None, help="Son kare (dahil); boş = sona kadar")
    ap.add_argument("--min-len", type=int, default=10,
                    help="Sayıma girmesi için bir izin en az görüldüğü kare sayısı")
    ap.add_argument("--trail", type=int, default=30, help="Çizilen iz çizgisi uzunluğu (kare)")
    ap.add_argument("--name", default=None, help="Çıktı klasörü adı (varsayılan: video adı)")
    ap.add_argument("--no-video", action="store_true", help="Çıktı videosu yazma (yalnız MOT)")
    ap.add_argument("--show", action="store_true", help="İşlerken pencerede göster")
    return ap.parse_args()


def open_source(src: str):
    import cv2
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"[HATA] Kaynak açılamadı: {src}")
    return cap


def crop_frame(frame, mode: str):
    h, w = frame.shape[:2]
    if mode == "left" or (mode == "auto" and w == 2 * h):
        return frame[:, : w // 2]
    return frame


def shown_classes(names: dict[int, str], counts: Counter) -> list[str]:
    """Sayaçta gösterilecek sınıflar: aktif sınıflar + sayılmış diğerleri."""
    return [n for n in names.values() if n in ACTIVE or counts.get(n)]


def draw(frame, tracks_now, names, trails, counts, active, idx):
    """ID'li kutular, iz çizgileri ve sayaç panelini çizer."""
    import cv2
    for tid, (x0, y0, x1, y1), cls, conf in tracks_now:
        name = names[cls]
        color = COLORS.get(name, DEFAULT_COLOR)
        pts = list(trails[tid])
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 2)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        label = f"{name} #{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x0, y0 - th - 6), (x0 + tw + 4, y0), color, -1)
        cv2.putText(frame, label, (x0 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)

    lines = [f"kare {idx}"] + [
        f"{n}: {active.get(n, 0)} aktif / {counts.get(n, 0)} toplam"
        for n in shown_classes(names, counts + active)]
    pw = 20 + max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] for s in lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + pw, 16 + 24 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (16, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main() -> int:
    args = parse_args()
    import cv2
    from ultralytics import YOLO

    weights, tracker = Path(args.weights), Path(args.tracker)
    if not weights.exists():
        print(f"[HATA] Ağırlık dosyası yok: {weights}")
        return 1
    if not tracker.exists():
        print(f"[HATA] Takipçi ayarı yok: {tracker}")
        return 1

    src_name = "kamera" + args.source if args.source.isdigit() else Path(args.source).stem
    out_dir = ROOT / "runs" / "track" / (args.name or src_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / src_name

    model = YOLO(str(weights))
    names = {int(k): v for k, v in model.names.items()}
    cap = open_source(args.source)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    last = args.end if args.end is not None else (total - 1 if total else None)

    print("[BİLGİ] Takip başlıyor:")
    print(f"  weights = {weights}\n  tracker = {tracker}\n  source  = {args.source}")
    print(f"  kareler = {args.start} .. {last if last is not None else 'son'}"
          f"  (video: {total or '?'} kare, {fps_in:.2f} fps)\n  çıktı   = {out_dir}")

    # Başlangıç karesine SIRAYLA ilerle (kare numaraları gt ile birebir kalsın).
    idx = 0
    while idx < args.start and cap.grab():
        idx += 1

    writer = None
    mot_lines: list[str] = []
    track_cls: dict[int, Counter] = defaultdict(Counter)
    track_len: Counter = Counter()
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=args.trail))
    counted: dict[int, str] = {}                      # sayıma giren iz -> sınıf
    crop_note = None
    t0, n_done = time.time(), 0

    try:
        while last is None or idx <= last:
            ok, frame = cap.read()
            if not ok:
                break
            frame = crop_frame(frame, args.crop)
            if crop_note is None:
                crop_note = f"{frame.shape[1]}x{frame.shape[0]}"
                print(f"  işlenen görüntü = {crop_note}")

            res = model.track(frame, persist=True, tracker=str(tracker), conf=args.conf,
                              iou=args.iou, imgsz=args.imgsz, device=args.device,
                              verbose=False)[0]
            tracks_now = []
            b = res.boxes
            if b is not None and b.id is not None:
                for (x0, y0, x1, y1), tid, cls, conf in zip(
                        b.xyxy.cpu().numpy(), b.id.int().cpu().tolist(),
                        b.cls.int().cpu().tolist(), b.conf.cpu().tolist()):
                    mot_lines.append(f"{idx},{tid},{x0:.2f},{y0:.2f},{x1 - x0:.2f},"
                                     f"{y1 - y0:.2f},{conf:.4f},{cls},-1,-1")
                    track_cls[tid][cls] += 1
                    track_len[tid] += 1
                    if track_len[tid] >= args.min_len and tid not in counted:
                        counted[tid] = names[track_cls[tid].most_common(1)[0][0]]
                    trails[tid].append((int((x0 + x1) / 2), int((y0 + y1) / 2)))
                    tracks_now.append((tid, (int(x0), int(y0), int(x1), int(y1)), cls, conf))

            if not args.no_video or args.show:
                # Ekrandaki "toplam": sayılmış izler + şu an görünen izler
                # (yeni iz min_len dolmadan da toplamda görünsün; aktif > toplam olmasın)
                shown = dict(counted)
                for tid, _, c, _ in tracks_now:
                    shown.setdefault(tid, names[c])
                counts = Counter(shown.values())
                active = Counter(names[c] for _, _, c, _ in tracks_now)
                vis = draw(frame.copy(), tracks_now, names, trails, counts, active, idx)
                if not args.no_video:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(str(stem) + "_takip_ham.mp4",
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
                    writer.write(vis)
                if args.show:
                    cv2.imshow("Sayzek takip", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            n_done += 1
            idx += 1
            if n_done % 300 == 0:
                print(f"  ... kare {idx - 1}  ({n_done / (time.time() - t0):.1f} FPS)")
    except KeyboardInterrupt:
        print("\n[DURDU] Kullanıcı durdurdu; o ana kadarki sonuçlar kaydediliyor.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.time() - t0
    if n_done == 0:
        print("[HATA] Hiç kare işlenmedi (başlangıç karesi videodan uzun olabilir).")
        return 1

    video_path = None
    if writer is not None:
        raw_v, video_path = Path(str(stem) + "_takip_ham.mp4"), Path(str(stem) + "_takip.mp4")
        print("[BİLGİ] Video H.264'e çevriliyor ...")
        if to_h264(raw_v, video_path):
            raw_v.unlink()
        else:
            raw_v.replace(video_path)
            print("[UYARI] H.264'e çevrilemedi (pip install imageio-ffmpeg); video mp4v "
                  "biçiminde kaldı, VLC ile açılabilir.")

    # Son sınıfları iz boyunca en sık sınıfla güncelle
    for tid in counted:
        counted[tid] = names[track_cls[tid].most_common(1)[0][0]]
    counts = Counter(counted.values())
    lengths = [track_len[t] for t in counted]

    Path(str(stem) + "_mot.txt").write_text("\n".join(mot_lines) + "\n", encoding="utf-8")
    summary = {
        "weights": str(weights), "tracker": str(tracker), "source": args.source,
        "names": names, "conf": args.conf, "imgsz": args.imgsz, "min_len": args.min_len,
        "start": args.start, "end": args.start + n_done - 1, "frames": n_done,
        "fps": round(n_done / elapsed, 2),
        "unique_counts": {n: counts.get(n, 0) for n in names.values()},
        "all_track_ids": len(track_len),
        "mean_track_len": round(sum(lengths) / len(lengths), 1) if lengths else 0,
    }
    Path(str(stem) + "_ozet.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n==================== TAKİP ÖZETİ ====================")
    print(f"İşlenen kare: {n_done}  ({summary['start']}..{summary['end']}), "
          f"hız: {summary['fps']} FPS")
    for n in shown_classes(names, counts):
        print(f"  {n:7s}: {counts.get(n, 0)} benzersiz nesne (>= {args.min_len} kare görülen)")
    print(f"Toplam açılan ID: {len(track_len)} | sayılan izlerin ort. uzunluğu: "
          f"{summary['mean_track_len']} kare")
    print(f"\n[OK] Çıktılar: {out_dir}")
    if video_path is not None:
        print(f"     video: {video_path.name}")
    print(f"     MOT  : {stem.name}_mot.txt  -> tracking/eval_mot.py ile ölçülebilir")
    return 0


if __name__ == "__main__":
    sys.exit(main())
