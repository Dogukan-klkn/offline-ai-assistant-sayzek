"""
Test setini GRUPLARA bölüp her grubu ayrı ölçer: modelin nerede zorlandığını
gösterir (hata analizi).

Gruplar (dosya adından):
    HIT-UAV  <gece/gündüz>_<irtifa>_<açı>_0_<indeks>  ->  zaman × irtifa bandı
             irtifa bandı: alçak 60–80 m, orta 90–110 m, yüksek 120–130 m
    BAMBI    tek grup (uçuş bazında ayrıntı için tracking/eval_mot.py)

Her grup için geçici bir görüntü listesi yazılır ve Ultralytics val çalıştırılır.
Çıktı: grup × sınıf (P, R, mAP50) tablosu + <project>/<name>/gruplar.json

Kullanım (repo kökünden; Colab'da DATA_YAML'ın test listesiyle):
    python training/eval_groups.py --weights models/best.pt --data configs/dataset.yaml --device 0
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
BANDS = (("alçak 60-80", 60, 80), ("orta 90-110", 90, 110), ("yüksek 120-130", 120, 130))


def group_of(name: str) -> str:
    src, _, stem = Path(name).stem.partition("__")
    if src == "hit-uav":
        dn, alt = stem.split("_")[:2]
        band = next(b for b, lo, hi in BANDS if lo <= int(alt) <= hi)
        return f"hit-uav {'gece' if dn == '1' else 'gündüz'} {band}"
    return src


def test_images(data_yaml: Path) -> list[Path]:
    """data.yaml'ın test girdisi: klasör ya da görüntü listesi (.txt)."""
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg.get("path", "")) if cfg.get("path") else Path()
    if base and not base.is_absolute():
        base = ROOT / base
    test = Path(cfg["test"])
    test = test if test.is_absolute() else base / test
    if test.suffix == ".txt":
        return [Path(ln) for ln in test.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sorted(p for p in test.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Grup bazında test değerlendirmesi")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/dataset.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--project", default=None, help="Çıktı üst klasörü (boş = runs/detect)")
    ap.add_argument("--name", default="gruplar")
    args = ap.parse_args()

    from ultralytics import YOLO
    import yaml

    data_yaml = Path(args.data)
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in test_images(data_yaml):
        groups[group_of(p.name)].append(p)

    model = YOLO(args.weights)
    names = model.names
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for g in sorted(groups):
            lst = Path(tmp) / f"{abs(hash(g))}.txt"
            lst.write_text("\n".join(p.resolve().as_posix() for p in groups[g]) + "\n",
                           encoding="utf-8")
            gy = Path(tmp) / f"{abs(hash(g))}.yaml"
            gy.write_text(yaml.safe_dump({"train": lst.as_posix(), "val": lst.as_posix(),
                                          "test": lst.as_posix(), "names": cfg["names"]},
                                         allow_unicode=True), encoding="utf-8")
            m = model.val(data=str(gy), split="test", imgsz=args.imgsz, device=args.device,
                          plots=False, verbose=False, workers=0, save_json=False)
            row = {"goruntu": len(groups[g])}
            for i, c in enumerate(m.box.ap_class_index):
                p, r, ap50, _ = m.box.class_result(i)
                row[names[int(c)]] = {"P": p, "R": r, "mAP50": ap50,
                                      "nesne": int(m.nt_per_class[int(c)])}
            results[g] = row

    print("\n" + "=" * 78)
    print(f"  GRUP BAZINDA TEST  ({args.weights})")
    print("=" * 78)
    print(f"  {'Grup':<34}{'görüntü':>8}   {'sınıf':<7}{'nesne':>6}{'P':>7}{'R':>7}{'mAP50':>8}")
    print("-" * 78)
    for g, row in results.items():
        first = True
        for cls in ("insan", "hayvan", "arac"):
            if cls not in row:
                continue
            c = row[cls]
            lead = f"  {g:<34}{row['goruntu']:>8}   " if first else " " * 47
            print(f"{lead}{cls:<7}{c['nesne']:>6}{c['P']:>7.3f}{c['R']:>7.3f}{c['mAP50']:>8.3f}")
            first = False
    print("=" * 78)

    out_dir = Path(args.project or ROOT / "runs" / "detect") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gruplar.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                     default=float), encoding="utf-8")
    print(f"[OK] {out_dir / 'gruplar.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
