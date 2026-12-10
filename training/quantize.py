"""
HAFTA 10 — Model optimizasyonu: ONNX dışa aktarma + doğruluk/hız ölçümü.

Son modeli (varsayılan models/v3_v8s_1024_s0.pt) ONNX'e çevirir ve her biçimi
aynı koşulda ölçer:

  export : ONNX FP32 ve FP16 (imgsz 1024); --int8 ile isteğe bağlı INT8 ONNX
           (kalibrasyon: veri setinin val bölümü). Dosyalar models/ altına
           <ad>_fp32.onnx, <ad>_fp16.onnx, <ad>_int8.onnx olarak yazılır.
  eval   : test bölümünde (configs/dataset.yaml, split=test) sınıf bazında
           P / R / mAP50 / mAP50-95.
  bench  : laptop gecikmesi; BAMBI test videosu 276'dan (sol termal yarı)
           kareler belleğe alınır, tek kare (batch 1) uçtan uca predict süresi
           ölçülür (ön işleme + çıkarım + NMS). Ölçüm sırasında GPU saati de
           kaydedilir (dizüstünde ısıl kısıtlama sonuçları değiştirir).

Ölçülen biçimler: pt-fp32, pt-fp16 (backend'deki gibi quantize=16), onnx-fp32,
onnx-fp16 ve (dosyası varsa) onnx-int8. Sonuçlar runs/quantize/<name>/
altına results.json ve results.md olarak yazılır (runs/ git dışında).

Kullanım (repo kökünden):
    python training/quantize.py export              # ONNX FP32 + FP16
    python training/quantize.py export --int8       # + INT8 (kalibrasyonlu)
    python training/quantize.py eval                # test mAP, tüm biçimler
    python training/quantize.py bench --frames 300  # gecikme/FPS
    python training/quantize.py all                 # üçü birden

ONNX'i GPU'da çalıştırmak için onnxruntime-gpu'nun CUDA sürümü PyTorch'unkiyle
uyumlu olmalı (torch cu124 -> onnxruntime-gpu 1.22, CUDA 12). Uyumsuzsa ORT
sessizce CPU'ya düşer; betik etkin sağlayıcıyı yazdırır ve sonuca kaydeder.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Windows konsolu (cp1252) Türkçe karakterleri yazamaz; UTF-8'e geç.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
# Ölçüm sırasında Ultralytics'in paket kurmaya / ağa çıkmaya çalışmasın.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "0")

FORMATS = ["pt-fp32", "pt-fp16", "onnx-fp32", "onnx-fp16", "onnx-int8"]
CLASS_ORDER = ["insan", "hayvan", "arac"]
DEFAULT_VIDEO = "data/raw/bambi-full/test_videos/276_matched_processed.mp4"


# ---------------------------------------------------------------- yardımcılar
def format_paths(weights: Path) -> dict[str, Path]:
    stem, d = weights.stem, weights.parent
    return {
        "pt-fp32": weights,
        "pt-fp16": weights,
        "onnx-fp32": d / f"{stem}_fp32.onnx",
        "onnx-fp16": d / f"{stem}_fp16.onnx",
        "onnx-int8": d / f"{stem}_int8.onnx",
    }


def pt_quantize(fmt: str):
    """Backend ile aynı: .pt FP16 için quantize=16; ONNX'te hassasiyet dosyada."""
    return 16 if fmt == "pt-fp16" else None


def set_datasets_dir() -> None:
    # evaluate.py / train.py ile aynı: veri yolları proje köküne göre çözülsün.
    try:
        from ultralytics import settings as ul_settings
        if ul_settings.get("datasets_dir") != str(ROOT):
            ul_settings.update({"datasets_dir": str(ROOT)})
    except Exception:
        pass


def gpu_state() -> dict:
    """nvidia-smi: anlık SM saati / güç / sıcaklık (yoksa boş)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        name, sm, smax, pw, temp = [x.strip() for x in out.split(",")]
        return {"gpu": name, "sm_mhz": float(sm), "sm_max_mhz": float(smax),
                "power_w": float(pw), "temp_c": float(temp)}
    except Exception:
        return {}


def ort_providers(path: Path) -> list[str]:
    try:
        import onnxruntime as ort
        try:
            ort.preload_dlls()   # PyTorch'un CUDA/cuDNN DLL'lerini kullan
        except Exception:
            pass
        s = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider",
                                                       "CPUExecutionProvider"])
        return s.get_providers()
    except Exception as e:  # pragma: no cover
        return [f"hata: {e}"]


def load_results(out_dir: Path) -> dict:
    f = out_dir / "results.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_results(out_dir: Path, res: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    (out_dir / "results.md").write_text(render_md(res), encoding="utf-8")


# ---------------------------------------------------------------- export
def do_export(args, res: dict) -> None:
    from ultralytics import YOLO

    paths = format_paths(args.weights)
    jobs = [("onnx-fp32", {}), ("onnx-fp16", {"quantize": 16})]
    if args.int8:
        jobs.append(("onnx-int8", {"quantize": 8, "data": args.data, "fraction": args.int8_fraction}))

    # Ultralytics çıktıyı ağırlığın yanına <stem>.onnx olarak yazar; her biçim
    # için geçici kopyadan dışa aktar, sonra hedef ada taşı.
    tmp = ROOT / "runs" / "quantize" / "_export"
    tmp.mkdir(parents=True, exist_ok=True)
    res.setdefault("export", {})
    for fmt, extra in jobs:
        src = tmp / args.weights.name
        shutil.copy2(args.weights, src)
        print(f"\n[EXPORT] {fmt}  imgsz={args.imgsz}  {extra}")
        t0 = time.perf_counter()
        out = YOLO(str(src)).export(format="onnx", imgsz=args.imgsz, device=args.device,
                                    batch=1, dynamic=False, simplify=True, **extra)
        dst = paths[fmt]
        shutil.move(out, dst)
        info = {"path": str(dst.relative_to(ROOT)).replace("\\", "/"),
                "mb": round(dst.stat().st_size / 2**20, 1),
                "seconds": round(time.perf_counter() - t0, 1)}
        res["export"][fmt] = info
        print(f"[EXPORT] -> {info}")
    res["export"]["pt"] = {"path": str(args.weights.relative_to(ROOT)).replace("\\", "/"),
                           "mb": round(args.weights.stat().st_size / 2**20, 1)}
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- eval
def do_eval(args, res: dict) -> None:
    from ultralytics import YOLO

    set_datasets_dir()
    res.setdefault("eval", {})
    for fmt, path in format_paths(args.weights).items():
        if fmt not in args.formats:
            continue
        if not path.exists():
            print(f"[ATLA] {fmt}: dosya yok ({path.name}); önce 'export' çalıştırın.")
            continue
        print(f"\n[EVAL] {fmt}  ({path.name})  split={args.split} imgsz={args.imgsz}")
        model = YOLO(str(path), task="detect")
        m = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                      batch=args.batch if path.suffix == ".pt" else 1,   # ONNX statik batch 1
                      device=args.device, conf=0.001, iou=0.6, quantize=pt_quantize(fmt),
                      plots=False, verbose=False, project=str(ROOT / "runs" / "quantize"),
                      name=f"_val_{fmt}", exist_ok=True)
        box, names = m.box, m.names
        row = {"GENEL": {"P": box.mp, "R": box.mr, "mAP50": box.map50, "mAP50-95": box.map}}
        for i, c in enumerate(m.ap_class_index):
            p, r, ap50, ap = box.class_result(i)
            row[names[int(c)]] = {"P": p, "R": r, "mAP50": ap50, "mAP50-95": ap}
        if path.suffix == ".onnx":
            row["providers"] = ort_providers(path)
        res["eval"][fmt] = row
        print("[EVAL] " + "  ".join(f"{k} {v['mAP50']:.3f}" for k, v in row.items()
                                    if isinstance(v, dict)))
        shutil.rmtree(ROOT / "runs" / "quantize" / f"_val_{fmt}", ignore_errors=True)


# ---------------------------------------------------------------- bench
def read_frames(video: Path, start: int, n: int):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"[HATA] Video açılamadı: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w >= 2 * h:          # BAMBI 2:1 kare: sol yarı termal (backend crop=auto)
            f = f[:, : w // 2]
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("[HATA] Videodan kare okunamadı.")
    return frames


def do_bench(args, res: dict) -> None:
    import torch
    from ultralytics import YOLO

    frames = read_frames(args.video, args.start_frame, args.frames)
    print(f"\n[BENCH] {len(frames)} kare, {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"imgsz={args.imgsz}, conf={args.conf}")
    res["bench_setup"] = {"video": str(args.video).replace("\\", "/"),
                          "start_frame": args.start_frame, "frames": len(frames),
                          "warmup": args.warmup, "imgsz": args.imgsz, "conf": args.conf,
                          "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
                          "torch": torch.__version__}
    res.setdefault("bench", {})
    for fmt, path in format_paths(args.weights).items():
        if fmt not in args.formats or not path.exists():
            continue
        model = YOLO(str(path), task="detect")
        kw = dict(imgsz=args.imgsz, conf=args.conf, iou=0.7, device=args.device,
                  quantize=pt_quantize(fmt), verbose=False)
        for f in frames[: args.warmup]:
            model.predict(f, **kw)
        lat, inf, clocks = [], [], []
        for i, f in enumerate(frames):
            t = time.perf_counter()
            r = model.predict(f, **kw)[0]
            lat.append((time.perf_counter() - t) * 1000)
            inf.append(r.speed["inference"])
            if i % 50 == 0:
                clocks.append(gpu_state().get("sm_mhz", 0.0))
        lat_sorted = sorted(lat)
        row = {"ms_mean": statistics.fmean(lat), "ms_p50": statistics.median(lat),
               "ms_p95": lat_sorted[int(0.95 * (len(lat) - 1))],
               "infer_ms_mean": statistics.fmean(inf),
               "fps": 1000 / statistics.fmean(lat),
               "sm_mhz_mean": statistics.fmean(clocks) if clocks else None}
        if path.suffix == ".onnx":
            row["providers"] = ort_providers(path)
        st = gpu_state()
        row["sm_max_mhz"], row["temp_c_end"] = st.get("sm_max_mhz"), st.get("temp_c")
        res["bench"][fmt] = row
        print(f"[BENCH] {fmt:<10} {row['ms_mean']:6.1f} ms (p95 {row['ms_p95']:.1f})  "
              f"{row['fps']:5.1f} FPS  çıkarım {row['infer_ms_mean']:.1f} ms  "
              f"GPU ~{row['sm_mhz_mean']:.0f} MHz")
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- rapor
def render_md(res: dict) -> str:
    out = [f"# Model optimizasyonu — {res.get('weights', '')}", ""]
    if res.get("export"):
        out += ["| Biçim | Dosya | MB |", "|---|---|---:|"]
        for k, v in res["export"].items():
            out.append(f"| {k} | {v['path']} | {v['mb']} |")
        out.append("")
    if res.get("eval"):
        out += [f"## Test doğruluğu (split={res.get('split')}, imgsz={res.get('imgsz')})", "",
                "| Biçim | insan | hayvan | araç | genel mAP50 | genel mAP50-95 | hayvan R |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for k, v in res["eval"].items():
            g = lambda c, m="mAP50": f"{v[c][m]:.3f}" if c in v else "-"
            out.append(f"| {k} | {g('insan')} | {g('hayvan')} | {g('arac')} | {g('GENEL')} | "
                       f"{g('GENEL', 'mAP50-95')} | {g('hayvan', 'R')} |")
        out.append("")
    if res.get("bench"):
        s = res.get("bench_setup", {})
        out += [f"## Gecikme ({s.get('cuda')}, {s.get('frames')} kare, batch 1)", "",
                "| Biçim | ort. ms | p95 ms | FPS | çıkarım ms | GPU MHz (ort.) | sağlayıcı |",
                "|---|---:|---:|---:|---:|---:|---|"]
        for k, v in res["bench"].items():
            prov = (v.get("providers") or ["torch"])[0].replace("ExecutionProvider", "")
            out.append(f"| {k} | {v['ms_mean']:.1f} | {v['ms_p95']:.1f} | {v['fps']:.1f} | "
                       f"{v['infer_ms_mean']:.1f} | {v['sm_mhz_mean'] or 0:.0f} | {prov} |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hafta 10: ONNX dışa aktarma + doğruluk/hız ölçümü")
    ap.add_argument("command", choices=["export", "eval", "bench", "all"])
    ap.add_argument("--weights", type=Path, default=Path("models/v3_v8s_1024_s0.pt"))
    ap.add_argument("--data", default="configs/dataset.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--imgsz", type=int, default=1024, help="model 1024 ile eğitildi")
    ap.add_argument("--batch", type=int, default=8, help="eval batch (.pt); ONNX hep 1")
    ap.add_argument("--device", default="0")
    ap.add_argument("--int8", action="store_true", help="export: INT8 ONNX da üret")
    ap.add_argument("--int8-fraction", type=float, default=0.25,
                    help="INT8 kalibrasyonunda kullanılacak val oranı")
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    ap.add_argument("--video", type=Path, default=Path(DEFAULT_VIDEO))
    ap.add_argument("--start-frame", type=int, default=2500)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--conf", type=float, default=0.10, help="bench: backend ile aynı eşik")
    ap.add_argument("--name", default=None, help="runs/quantize/<name> (boş = ağırlık adı)")
    args = ap.parse_args()

    if not args.weights.exists():
        print(f"[HATA] Model bulunamadı: {args.weights}")
        return 1
    args.weights = args.weights.resolve()
    out_dir = ROOT / "runs" / "quantize" / (args.name or args.weights.stem)
    res = load_results(out_dir)
    res.update({"weights": str(args.weights.relative_to(ROOT)).replace("\\", "/"),
                "imgsz": args.imgsz, "split": args.split})
    print(f"[BİLGİ] GPU: {gpu_state() or 'yok'}")

    if args.command in ("export", "all"):
        do_export(args, res)
        save_results(out_dir, res)
    if args.command in ("eval", "all"):
        do_eval(args, res)
        save_results(out_dir, res)
    if args.command in ("bench", "all"):
        do_bench(args, res)
        save_results(out_dir, res)

    print(f"\n[BİLGİ] Sonuçlar: {out_dir.relative_to(ROOT)}/results.md\n")
    print(render_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
