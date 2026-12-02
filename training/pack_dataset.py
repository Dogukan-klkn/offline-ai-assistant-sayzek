"""
data/processed'ı Google Drive'a yüklenecek SÜRÜMLÜ bir pakete dönüştürür.

ÇIKTI (varsayılan data/packages/, git dışı):
    <ad>.zip              train|val|test/{images,labels} + MANIFEST.json
    <ad>.MANIFEST.json    paketin dışında da bir kopya (Drive'da açmadan okunur)

Görüntüler zaten sıkıştırılmış (JPEG) olduğu için zip SIKIŞTIRMASIZ (stored)
yazılır: paketleme ve Colab'da açma hızlı olur, boyut neredeyse aynı kalır.

Manifest'e paketin adı ve zip md5'i eklenir. Colab defteri açtıktan sonra
test parmak izini manifest ile karşılaştırır.

Kullanım (repo kökünden):
    python training/prepare_dataset.py        # önce veri setini üret
    python training/pack_dataset.py --name sayzek_v2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS = ("train", "val", "test")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="data/processed -> sürümlü zip paketi")
    ap.add_argument("--src", default="data/processed")
    ap.add_argument("--out", default="data/packages")
    ap.add_argument("--name", required=True, help="Paket adı, ör. sayzek_v2")
    ap.add_argument("--force", action="store_true", help="Aynı adlı paketin üzerine yaz")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    manifest_path = src / "MANIFEST.json"
    if not manifest_path.exists():
        print(f"[HATA] {manifest_path} yok. Önce: python training/prepare_dataset.py")
        return 1
    zpath = out / f"{args.name}.zip"
    if zpath.exists() and not args.force:
        print(f"[HATA] {zpath} zaten var. Sürüm adını değiştirin ya da --force verin.")
        return 1
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["paket"] = args.name

    files = [p for s in SPLITS for p in sorted((src / s).rglob("*"))
             if p.is_file() and p.suffix != ".cache"]
    print(f"[BİLGİ] {len(files)} dosya paketleniyor -> {zpath}")
    tmp = zpath.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, p in enumerate(files, 1):
            zf.write(p, p.relative_to(src).as_posix())
            if i % 2000 == 0:
                print(f"  ... {i}/{len(files)}")
        zf.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    tmp.replace(zpath)

    manifest["zip_md5"] = md5_of(zpath)
    manifest["zip_bayt"] = zpath.stat().st_size
    (out / f"{args.name}.MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ PAKET ================")
    print(f"Dosya   : {zpath}  ({zpath.stat().st_size / 1e9:.2f} GB)")
    print(f"md5     : {manifest['zip_md5']}")
    print(f"Kaynak  : {', '.join(manifest['kaynaklar'])}")
    print(f"Test izi: {manifest['parmak_izi']['test']}")
    print("\n[OK] Drive'a yükleyin:  MyDrive/sayzek/datasets/")
    print(f"     {zpath.name}  ve  {args.name}.MANIFEST.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
