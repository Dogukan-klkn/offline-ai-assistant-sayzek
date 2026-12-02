"""
Colab yardımcıları: Drive'daki veri paketini hazırlar ve eğitim için veri
yapılandırması (YOLO data.yaml) üretir. colab/train_colab.ipynb kullanır.

    prepare_data()  Drive'daki <paket>.zip'i Colab'ın YEREL diskine kopyalayıp
                    açar (Drive'dan doğrudan okumak eğitimi çok yavaşlatır) ve
                    test parmak izini manifest ile doğrular.
    make_yaml()     Kaynak filtresiyle (ör. birdsai hariç) görüntü listeleri ve
                    data.yaml yazar. TEST HİÇBİR ZAMAN FİLTRELENMEZ: tüm
                    deneyler aynı test setinde ölçülür.

Laptopta da çalışır (testlenebilir); Colab'a özgü bir şey içermez.
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import SPLITS, split_fingerprint  # noqa: E402

CLASS_NAMES = ["insan", "hayvan", "arac", "silah", "techizat"]


def prepare_data(zip_on_drive: str | Path, local_root: str | Path = "/content/data") -> dict:
    """Paketi yerel diske kopyala + aç (zaten açıksa atla); manifest'i döndür."""
    zip_on_drive, local_root = Path(zip_on_drive), Path(local_root)
    name = zip_on_drive.stem
    target = local_root / name
    done = target / ".hazir"
    if done.exists():
        print(f"[BİLGİ] {name} zaten hazır: {target}")
    else:
        if not zip_on_drive.exists():
            raise FileNotFoundError(f"Paket bulunamadı: {zip_on_drive}")
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        local_zip = local_root / zip_on_drive.name
        print(f"[BİLGİ] Kopyalanıyor: {zip_on_drive} -> {local_zip}")
        shutil.copy2(zip_on_drive, local_zip)
        print("[BİLGİ] Açılıyor ...")
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(target)
        local_zip.unlink()
        done.write_text("ok")

    manifest = json.loads((target / "MANIFEST.json").read_text(encoding="utf-8"))
    fp = split_fingerprint(target / "test")
    if fp != manifest["parmak_izi"]["test"]:
        raise RuntimeError(f"Test parmak izi uyuşmuyor: {fp} != {manifest['parmak_izi']['test']}"
                           " — paket bozuk olabilir, .hazir dosyasını silip tekrar çalıştırın.")
    counts = {s: sum(c[s] for c in manifest["goruntu"].values()) for s in SPLITS}
    print(f"[OK] {name}: train={counts['train']} val={counts['val']} test={counts['test']} "
          f"| kaynaklar: {', '.join(manifest['kaynaklar'])} | test izi doğrulandı")
    return manifest


def make_yaml(data_dir: str | Path, out_yaml: str | Path, exclude: list[str] | None = None) -> Path:
    """Kaynak filtresiyle train/val listeleri + data.yaml. Test filtrelenmez."""
    data_dir, out_yaml = Path(data_dir).resolve(), Path(out_yaml)
    exclude = list(exclude or [])
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    lists = {}
    for s in SPLITS:
        imgs = sorted((data_dir / s / "images").glob("*"))
        if s != "test":
            imgs = [p for p in imgs if p.name.split("__", 1)[0] not in exclude]
        lst = out_yaml.parent / f"{out_yaml.stem}_{s}.txt"
        lst.write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")
        lists[s] = (lst, len(imgs))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    out_yaml.write_text(
        f"# colab_setup.make_yaml ile üretildi; dışlanan kaynaklar: {exclude or 'yok'}\n"
        f"train: {lists['train'][0].as_posix()}\n"
        f"val: {lists['val'][0].as_posix()}\n"
        f"test: {lists['test'][0].as_posix()}\n"
        f"names:\n{names}\n", encoding="utf-8")
    print(f"[OK] {out_yaml}  train={lists['train'][1]} val={lists['val'][1]} "
          f"test={lists['test'][1]}  (dışlanan: {exclude or 'yok'})")
    return out_yaml
