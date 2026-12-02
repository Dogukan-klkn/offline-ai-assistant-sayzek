"""
HAFTA 9 (ek) — BAMBI tam veri setinden seçili uçuşları HIZLI indirir.

Resmî `download_from_zenodo.py` her dosyayı tek bağlantıyla indirir; Zenodo
bağlantı başına hızı sınırladığında bu çok yavaşlar (ölçülen: ~0,06 MB/s).
Bu betik her zip'i 4 MB'lık parçalara böler ve parçaları PARALEL bağlantılarla
çeker (ölçülen: 8 bağlantıyla ~1,7 MB/s, 24 bağlantıyla ~2,8 MB/s).

Özellikler:
  - Kaldığı yerden devam: kesilirse (Ctrl+C, ağ hatası) aynı komut tamamlanan
    parçaları atlar (<id>.zip.part + <id>.zip.progress).
  - Takılan parça zaman aşımına uğrar ve yeniden denenir.
  - İndirme Zenodo'nun md5 değeriyle DOĞRULANIR; bozuk dosya açılmaz.
  - Resmî araçla aynı çıktı: zip, çıktı klasörüne açılır ve silinir.

Uçuş -> Zenodo kaydı eşlemesi resmî depodaki zenodo_upload_summary.json'dan
okunur (data/raw/bambi-full/Dataset).

Kullanım (repo kökünden):
    python training/download_bambi_full.py -f 176 22 221
    python training/download_bambi_full.py -f 221 --connections 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    import requests
except ImportError:
    print("[HATA] 'requests' gerekli: pip install requests")
    sys.exit(1)

API = "https://zenodo.org/api/records/{}"
CHUNK = 4 * 1024 * 1024         # parça boyutu (4 MB; küçük dosyalar da paralel insin)
TIMEOUT = (15, 60)              # (bağlanma, okuma) saniye
RETRIES = 12


def load_index(summary: Path) -> dict[str, int]:
    """uçuş id -> Zenodo kayıt (deposition) id."""
    index = {}
    for part in json.loads(summary.read_text(encoding="utf-8")):
        for fid in part["flights"]:
            index[str(fid)] = part["deposition_id"]
    return index


def record_files(dep_id: int) -> dict[str, dict]:
    """Kayıttaki dosyalar: ad -> {size, md5, url}."""
    for attempt in range(5):
        try:
            r = requests.get(API.format(dep_id), timeout=(15, 120))
            r.raise_for_status()
            out = {}
            for f in r.json().get("files", []):
                out[f["key"]] = {
                    "size": f["size"],
                    "md5": f.get("checksum", "").removeprefix("md5:"),
                    "url": f["links"]["self"],
                }
            return out
        except requests.RequestException as e:
            print(f"  [UYARI] Kayıt {dep_id} okunamadı ({e}); tekrar deneniyor...")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Zenodo kaydı okunamadı: {dep_id}")


def already_done(fid: str, out: Path) -> bool:
    """Resmî araçla aynı ölçüt: video ve etiket dosyası açılmış mı?"""
    return ((out / f"{fid}_matched_processed.mp4").exists()
            and (out / f"{fid}_gt.txt").exists())


def fetch_chunk(url: str, part: Path, start: int, end: int, stop: threading.Event) -> int:
    """[start, end] aralığını indirip .part dosyasına yazar; yazılan bayt sayısı."""
    expected = end - start + 1
    for attempt in range(RETRIES):
        if stop.is_set():
            raise KeyboardInterrupt
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                             timeout=TIMEOUT, stream=True)
            if r.status_code != 206:
                raise requests.RequestException(f"HTTP {r.status_code} (206 bekleniyordu)")
            buf = bytearray()
            for block in r.iter_content(256 * 1024):
                if stop.is_set():
                    raise KeyboardInterrupt
                buf.extend(block)
            if len(buf) != expected:
                raise requests.RequestException(f"eksik parça {len(buf)}/{expected}")
            with open(part, "r+b") as fh:
                fh.seek(start)
                fh.write(buf)
            return expected
        except requests.RequestException:
            time.sleep(min(2 * (attempt + 1), 15))
    raise RuntimeError(f"Parça indirilemedi: {start}-{end}")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_flight(fid: str, info: dict, out: Path, connections: int) -> None:
    size, url = info["size"], info["url"]
    part = out / f"flight_{fid}.zip.part"
    prog = out / f"flight_{fid}.zip.progress"

    ranges = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
    done: set[int] = set()
    if part.exists() and prog.exists() and part.stat().st_size == size:
        done = set(json.loads(prog.read_text()))
    else:
        with open(part, "wb") as fh:
            fh.truncate(size)
        prog.write_text("[]")

    todo = [i for i in range(len(ranges)) if i not in done]
    got = sum(ranges[i][1] - ranges[i][0] + 1 for i in done)
    print(f"  ⬇  flight_{fid}.zip  {size / 1e6:.0f} MB"
          + (f"  (devam: %{got * 100 // size} hazır)" if done else ""))

    stop = threading.Event()
    t0, got0, last = time.time(), got, 0.0
    with ThreadPoolExecutor(max_workers=connections) as pool:
        futs = {pool.submit(fetch_chunk, url, part, *ranges[i], stop): i for i in todo}
        try:
            for fut in as_completed(futs):
                got += fut.result()
                done.add(futs[fut])
                prog.write_text(json.dumps(sorted(done)))
                now = time.time()
                if now - last > 1.0 or got == size:
                    speed = (got - got0) / max(now - t0, 1e-6) / 1e6
                    print(f"\r     {got / 1e6:7.0f} / {size / 1e6:.0f} MB "
                          f"(%{got * 100 // size})  {speed:.2f} MB/s   ", end="", flush=True)
                    last = now
        except BaseException:
            stop.set()
            for f in futs:
                f.cancel()
            print("\n  [DURDU] İlerleme kaydedildi; aynı komutla devam edebilirsiniz.")
            raise
    print()

    if info["md5"]:
        print("     md5 doğrulanıyor...", end="", flush=True)
        if md5_of(part) != info["md5"]:
            part.unlink(missing_ok=True)
            prog.unlink(missing_ok=True)
            raise RuntimeError(f"flight_{fid}: md5 uyuşmadı — dosya silindi, tekrar çalıştırın")
        print(" tamam")

    zpath = out / f"flight_{fid}.zip"
    part.replace(zpath)
    prog.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out)
    zpath.unlink()
    print(f"     ✅ açıldı: {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="BAMBI uçuşlarını paralel indir")
    ap.add_argument("-f", "--flights", nargs="+", required=True, help="Uçuş id'leri")
    ap.add_argument("-o", "--out", default="data/raw/bambi-full/downloads")
    ap.add_argument("--summary",
                    default="data/raw/bambi-full/Dataset/flight_metadata/zenodo_upload_summary.json")
    ap.add_argument("--connections", type=int, default=16, help="Paralel bağlantı sayısı")
    args = ap.parse_args()

    out, summary = Path(args.out), Path(args.summary)
    if not summary.exists():
        print(f"[HATA] Özet dosyası yok: {summary}")
        return 1
    out.mkdir(parents=True, exist_ok=True)

    index = load_index(summary)
    unknown = [f for f in args.flights if f not in index]
    if unknown:
        print(f"[HATA] Bilinmeyen uçuş id: {unknown}")
        return 1

    # Resmî aracın bıraktığı yarım/boş zip'ler yeni indirmeyi bozmasın.
    for fid in args.flights:
        z = out / f"flight_{fid}.zip"
        if z.exists() and not already_done(fid, out):
            z.unlink()

    wanted = [f for f in args.flights if not already_done(f, out)]
    skipped = len(args.flights) - len(wanted)
    print(f"📥 {len(wanted)} uçuş indirilecek ({skipped} zaten var), "
          f"{args.connections} paralel bağlantı")

    files_cache: dict[int, dict] = {}
    ok, failed = 0, []
    t_start = time.time()
    try:
        for fid in wanted:
            dep = index[fid]
            if dep not in files_cache:
                files_cache[dep] = record_files(dep)
            info = files_cache[dep].get(f"flight_{fid}.zip")
            if info is None:
                print(f"  ❌ flight_{fid}.zip kayıtta bulunamadı")
                failed.append(fid)
                continue
            try:
                download_flight(fid, info, out, args.connections)
                ok += 1
            except (RuntimeError, zipfile.BadZipFile) as e:
                print(f"\n  ❌ {e}")
                failed.append(fid)
    except KeyboardInterrupt:
        print("\n[DURDURULDU] Tekrar çalıştırınca kaldığı yerden devam eder.")
        return 130

    mins = (time.time() - t_start) / 60
    print(f"\n{'─' * 50}\n✅ Bitti: indirilen={ok}, atlanan={skipped}, "
          f"hatalı={len(failed)}  ({mins:.1f} dk)")
    if failed:
        print(f"   Hatalı uçuşlar (tekrar çalıştırın): {' '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
