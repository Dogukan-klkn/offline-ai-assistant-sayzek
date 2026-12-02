"""
HIT-UAV'ı OTURUM (çekim konumu) düzeyinde yeniden böler.

NEDEN: HIT-UAV'ın orijinal bölmesi görüntü düzeyinde rastgeledir. Aynı uçuşun
art arda çekilmiş, neredeyse aynı kareleri hem train'e hem test'e düşer; test
sonucu gerçek genellemeyi değil "ezberi" ölçer. (Ölçülen: 18 oturumun hepsi
orijinal bölmede train/val/test'e dağılmış.)

OTURUM TESPİTİ: Dosya adı  <gece/gündüz>_<irtifa>_<açı>_0_<indeks>.jpg
İndeks çekim sırasını verir. Bir konumda drone irtifayı (60→130 m) ve kamera
açısını (30→90°) adım adım tarar. Yeni oturum şu durumlarda başlar:
    - gece/gündüz değişir,
    - irtifa düşer (tarama başa döndü),
    - irtifa aynıyken açı düşer.
İndeks boşlukları tek başına sınır sayılmaz (aynı taramanın devamı olabilir);
belirsizlikte oturumlar birleşik kalır -> sızıntı riski yerine kaba bölme.

BÖLME: Her oturum BÜTÜN OLARAK tek bölmeye gider. Gece ve gündüz oturumları
ayrı ayrı, --seed ile karıştırılıp hedef oranlara (varsayılan 70/10/20)
açgözlü biçimde dağıtılır.

SEED SEÇİMİ (varsayılan 32): Seed, model sonucuna bakılmadan yalnız kapsama
ölçütleriyle seçildi: her bölmede gece + gündüz; testte 60–130 m arası TÜM
irtifalar; test ~%20, val ~%10; testte insan ve araç dengeli (2278 / 2254).
seed=42 testte alçak irtifa (60–70 m) bırakmıyordu.

GİRDİ : orijinal HIT-UAV (images|labels/{train,val,test}, dataset.yaml)
ÇIKTI : aynı düzen, oturum düzeyinde bölünmüş + oturumlar.csv
        (prepare_dataset.py bunu okur)

Kullanım (repo kökünden):
    python training/split_hituav.py
    python training/split_hituav.py --src data/hit-uav-download --out data/raw/hit-uav --seed 32
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS = ("train", "val", "test")


def parse(name: str) -> tuple[str, int, int, int]:
    """'1_60_30_0_00012' -> (gece/gündüz, irtifa, açı, indeks)."""
    dn, alt, ang, _, idx = name.split("_")
    return dn, int(alt), int(ang), int(idx)


def collect(src: Path) -> list[tuple[int, str, int, int, Path, Path]]:
    """Tüm bölmelerdeki (indeks, gece/gündüz, irtifa, açı, görüntü, etiket)."""
    rows = []
    for split in SPLITS:
        for img in (src / "images" / split).glob("*.jpg"):
            lbl = src / "labels" / split / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            dn, alt, ang, idx = parse(img.stem)
            rows.append((idx, dn, alt, ang, img, lbl))
    rows.sort(key=lambda r: r[0])
    return rows


def sessions(rows) -> list[list]:
    out = [[rows[0]]]
    for a, b in zip(rows, rows[1:]):
        new = b[1] != a[1] or b[2] < a[2] or (b[2] == a[2] and b[3] < a[3])
        (out.append([b]) if new else out[-1].append(b))
    return out


def assign(sess: list[list], ratios: dict[str, float], seed: int) -> list[str]:
    """Gece ve gündüz ayrı: oturumları hedef oranlara açgözlü dağıtır."""
    result = [""] * len(sess)
    for dn in ("0", "1"):
        ids = [i for i, s in enumerate(sess) if s[0][1] == dn]
        ids.sort(key=lambda i: hashlib.md5(f"{seed}:{sess[i][0][0]}".encode()).hexdigest())
        total = sum(len(sess[i]) for i in ids)
        have = Counter()
        for i in ids:
            # en çok eksiği olan bölme (oransal); eşitlikte train
            need = {s: ratios[s] * total - have[s] for s in SPLITS}
            pick = max(SPLITS, key=lambda s: (need[s] / max(ratios[s], 1e-9), s == "train"))
            result[i] = pick
            have[pick] += len(sess[i])
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="HIT-UAV oturum düzeyinde yeniden bölme")
    ap.add_argument("--src", default="data/hit-uav-download", help="Orijinal HIT-UAV")
    ap.add_argument("--out", default="data/raw/hit-uav")
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=32,
                    help="Kapsama ölçütleriyle seçildi (docstring'e bakın)")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if not (src / "images").is_dir():
        print(f"[HATA] Orijinal HIT-UAV bulunamadı: {src}")
        return 1
    if src.resolve() == out.resolve():
        print("[HATA] --src ve --out aynı olamaz.")
        return 1
    rows = collect(src)
    if not rows:
        print(f"[HATA] {src} içinde görüntü yok.")
        return 1

    sess = sessions(rows)
    ratios = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    split_of = assign(sess, ratios, args.seed)

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    for meta in ("dataset.yaml", "data.yaml", "classes.txt"):
        if (src / meta).exists():
            shutil.copy2(src / meta, out / meta)

    n_img, n_obj = Counter(), Counter()
    table = []
    for k, (s, dst) in enumerate(zip(sess, split_of), 1):
        for idx, dn, alt, ang, img, lbl in s:
            shutil.copy2(img, out / "images" / dst / img.name)
            shutil.copy2(lbl, out / "labels" / dst / lbl.name)
            n_obj[dst] += sum(1 for ln in lbl.read_text().splitlines() if ln.strip())
        n_img[dst] += len(s)
        alts = sorted({r[2] for r in s})
        table.append({"oturum": k, "bolme": dst, "gece_gunduz": "gece" if s[0][1] == "1" else "gunduz",
                      "indeks": f"{s[0][0]}-{s[-1][0]}", "irtifa": f"{alts[0]}-{alts[-1]}",
                      "goruntu": len(s)})

    with open(out / "oturumlar.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    total = sum(n_img.values())
    print(f"[BİLGİ] {len(rows)} görüntü, {len(sess)} oturum (seed={args.seed})\n")
    print(f"{'#':>3} {'bölme':6} {'zaman':7} {'indeks':>12} {'irtifa':>8} {'görüntü':>8}")
    for t in table:
        print(f"{t['oturum']:>3} {t['bolme']:6} {t['gece_gunduz']:7} {t['indeks']:>12} "
              f"{t['irtifa']:>8} {t['goruntu']:>8}")
    print("\n================ ÖZET ================")
    for s in SPLITS:
        days = sum(1 for t in table if t["bolme"] == s and t["gece_gunduz"] == "gunduz")
        nights = sum(1 for t in table if t["bolme"] == s and t["gece_gunduz"] == "gece")
        print(f"{s:5s}: {n_img[s]:5d} görüntü (%{100 * n_img[s] / total:4.1f}), "
              f"{n_obj[s]:6d} nesne, oturum: {days} gündüz + {nights} gece")
    print(f"\n[OK] {out}/  (oturum listesi: {out / 'oturumlar.csv'})")
    print("     Sıradaki adım: python training/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
