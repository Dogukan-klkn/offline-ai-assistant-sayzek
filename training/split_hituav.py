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

BÖLME: Her oturum BÜTÜN OLARAK tek bölmeye gider. Atama rastgele değil,
DENGELİ ARAMA ile bulunur (deterministik, seed yok):
    - Gece ve gündüz katmanlarının her birinde tüm atamalar denenir
      (6 gündüz + 10 gece oturumu -> 3^6 + 3^10 aday, < 1 sn).
    - Hata = her katmanda {görüntü, insan, araç} için bölme payının hedef
      orandan (varsayılan 70/10/20) mutlak sapmalarının toplamı.
    - Kısıtlar: her bölmede gece + gündüz oturumu; test 60–130 m arası TÜM
      irtifaları kapsar. Katmanların en iyi adayları birleştirilir.
Araç sayımı Car + OtherVehicle (Bicycle projede eşlenmez, bkz. class_mapping).

NEDEN (sayzek_v3): Önceki seed tabanlı bölme (v2, seed 32) yalnız görüntü
sayısını dengeliyordu; test insanının %91'i tek bir gündüz oturumundaydı,
eğitimde gündüz insanı yalnız 656'ydı. Ölçüt model sonucundan bağımsızdır.

GİRDİ : orijinal HIT-UAV (images|labels/{train,val,test}, dataset.yaml)
ÇIKTI : aynı düzen, oturum düzeyinde bölünmüş + oturumlar.csv
        (prepare_dataset.py bunu okur)

Kullanım (repo kökünden):
    python training/split_hituav.py
    python training/split_hituav.py --src data/hit-uav-download --out data/raw/hit-uav
"""
from __future__ import annotations

import argparse
import csv
import itertools
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SPLITS = ("train", "val", "test")
# HIT-UAV sınıf indeksleri: 0 Person, 1 Car, 2 Bicycle, 3 OtherVehicle, 4 DontCare
PERSON, VEHICLE = {"0"}, {"1", "3"}
QUANTITIES = ("img", "insan", "arac")
TOP_K = 300  # katman başına birleştirmeye aktarılan en iyi aday sayısı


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


def session_stats(s: list) -> dict:
    """Oturumun görüntü, insan, araç sayısı ve irtifaları."""
    n = Counter()
    for row in s:
        for ln in row[5].read_text().splitlines():
            if ln.strip():
                n[ln.split()[0]] += 1
    return {"img": len(s), "insan": sum(n[c] for c in PERSON),
            "arac": sum(n[c] for c in VEHICLE), "alts": {row[2] for row in s}}


def stratum_error(stats: list[dict], ids: list[int], asg: tuple, ratios: dict) -> float:
    err = 0.0
    for q in QUANTITIES:
        total = sum(stats[i][q] for i in ids) or 1
        for s in SPLITS:
            have = sum(stats[i][q] for i, a in zip(ids, asg) if a == s)
            err += abs(have / total - ratios[s])
    return err


def assign(sess: list[list], ratios: dict[str, float]) -> tuple[list[str], float]:
    """Katman (gece/gündüz) başına tam arama + test irtifa kapsamı kısıtı."""
    stats = [session_stats(s) for s in sess]
    layers = []
    for dn in ("0", "1"):
        ids = [i for i, s in enumerate(sess) if s[0][1] == dn]
        cands = sorted((stratum_error(stats, ids, asg, ratios), asg)
                       for asg in itertools.product(SPLITS, repeat=len(ids))
                       if set(asg) == set(SPLITS))
        layers.append((ids, cands[:TOP_K]))

    all_alts = set().union(*(st["alts"] for st in stats))
    best = None
    (ids0, c0), (ids1, c1) = layers
    for (e0, a0), (e1, a1) in itertools.product(c0, c1):
        if best and e0 + e1 >= best[0]:
            continue
        m = dict(zip(ids0, a0)) | dict(zip(ids1, a1))
        test_alts = set().union(*(stats[i]["alts"] for i, s in m.items() if s == "test"))
        if test_alts == all_alts:
            best = (e0 + e1, m)
    if best is None:
        raise RuntimeError("Kısıtları sağlayan atama bulunamadı (TOP_K artırılabilir).")
    return [best[1][i] for i in range(len(sess))], best[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="HIT-UAV oturum düzeyinde yeniden bölme")
    ap.add_argument("--src", default="data/hit-uav-download", help="Orijinal HIT-UAV")
    ap.add_argument("--out", default="data/raw/hit-uav")
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.20)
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
    split_of, err = assign(sess, ratios)

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    for meta in ("dataset.yaml", "data.yaml", "classes.txt"):
        if (src / meta).exists():
            shutil.copy2(src / meta, out / meta)

    n = {s: Counter() for s in SPLITS}
    table = []
    for k, (s, dst) in enumerate(zip(sess, split_of), 1):
        for idx, dn, alt, ang, img, lbl in s:
            shutil.copy2(img, out / "images" / dst / img.name)
            shutil.copy2(lbl, out / "labels" / dst / lbl.name)
        st = session_stats(s)
        n[dst].update({q: st[q] for q in QUANTITIES})
        alts = sorted(st["alts"])
        table.append({"oturum": k, "bolme": dst, "gece_gunduz": "gece" if s[0][1] == "1" else "gunduz",
                      "indeks": f"{s[0][0]}-{s[-1][0]}", "irtifa": f"{alts[0]}-{alts[-1]}",
                      "goruntu": len(s), "insan": st["insan"], "arac": st["arac"]})

    with open(out / "oturumlar.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    tot = {q: sum(n[s][q] for s in SPLITS) or 1 for q in QUANTITIES}
    print(f"[BİLGİ] {len(rows)} görüntü, {len(sess)} oturum, denge hatası {err:.3f}\n")
    print(f"{'#':>3} {'bölme':6} {'zaman':7} {'indeks':>12} {'irtifa':>8} "
          f"{'görüntü':>8} {'insan':>6} {'araç':>6}")
    for t in table:
        print(f"{t['oturum']:>3} {t['bolme']:6} {t['gece_gunduz']:7} {t['indeks']:>12} "
              f"{t['irtifa']:>8} {t['goruntu']:>8} {t['insan']:>6} {t['arac']:>6}")
    print("\n================ ÖZET ================")
    for s in SPLITS:
        days = sum(1 for t in table if t["bolme"] == s and t["gece_gunduz"] == "gunduz")
        nights = sum(1 for t in table if t["bolme"] == s and t["gece_gunduz"] == "gece")
        print(f"{s:5s}: " + ", ".join(f"{q} {n[s][q]:5d} (%{100 * n[s][q] / tot[q]:4.1f})"
                                      for q in QUANTITIES)
              + f" | oturum: {days} gündüz + {nights} gece")
    print(f"\n[OK] {out}/  (oturum listesi: {out / 'oturumlar.csv'})")
    print("     Sıradaki adım: python training/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
