"""
Command 208 - download VED after the registration (https://osf.io/pe3z2) and unpack the weekly files.
It never opens a data file: it only downloads, hashes, unpacks and lists file names. Runs no analysis.

First, once:   pip install py7zr
Usage (from D:\\hiwa\\IOT02):   python download_ved.py
Writes raw\\ved\\ (data), results\\ved\\OSF_URL.txt and results\\ved\\ved_download_log.txt
"""
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

try:
    import py7zr
except ImportError:
    sys.exit("Run this first:   pip install py7zr")

OSF = "https://osf.io/pe3z2"
SOURCE = "https://github.com/gsoh/VED/archive/refs/heads/master.zip"
root = Path(__file__).resolve().parent
out, raw = root / "results" / "ved", root / "raw" / "ved"
box, weeks = raw / "source", raw / "weeks"
log = out / "ved_download_log.txt"


def say(t):
    print(t, flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')}  {t}\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    frozen = json.loads((out / "freeze.json").read_text(encoding="utf-8"))["files"]
    changed = [Path(f).name for f, h in frozen.items() if not Path(f).exists() or sha(Path(f)) != h]
    if changed or sha(out / "freeze.json") != "1728ff46ab1f6c6e90c49a0e4375cee1773cd6110dc6b8d3bed109e722b1303c":
        sys.exit(f"Not the registered files: {changed or 'freeze.json'}. Nothing was downloaded.")
    if weeks.exists() and any(weeks.rglob("*.csv")):
        sys.exit("The weekly files are already there. Nothing was done.")
    if shutil.disk_usage(root).free < 15e9:
        sys.exit("Less than 15 GB free on this disk. Free some space first.")
    (out / "OSF_URL.txt").write_text(OSF + "\n", encoding="utf-8")
    box.mkdir(parents=True, exist_ok=True)
    say(f"registered files unchanged; registration {OSF}, 2026-12-25 11:20 UTC")

    target = box / "VED-master.zip"
    if not target.exists():
        say(f"download starts: {SOURCE}")
        part, n = target.with_suffix(".part"), 0
        req = urllib.request.Request(SOURCE, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
                n += 1
                if n % 25 == 0:
                    print(f"   {n} MB", flush=True)
        if not zipfile.is_zipfile(part):
            sys.exit("The download is incomplete. Run the same command again.")
        part.rename(target)
    say(f"downloaded: {target.name}, {target.stat().st_size / 1e6:.0f} MB, sha256 {sha(target)}")

    with zipfile.ZipFile(target) as z:
        for i in z.infolist():
            if not i.is_dir():
                say(f"   in the repository: {i.filename} ({i.file_size / 1e6:.1f} MB)")
        names = [i for i in z.infolist() if re.search(r"\.7z(\.\d+)?$", i.filename, re.I)]
        if not names or min(i.file_size for i in names) < 10_000:
            sys.exit("No complete .7z archive in the repository. Send this output.")
        for i in names:
            with z.open(i) as a, open(box / Path(i.filename).name, "wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
    pieces = sorted(box.glob("*.7z.[0-9]*"))
    for first in [p for p in pieces if int(p.suffix[1:]) == 1]:            # one archive cut in pieces: join them
        with open(first.with_suffix(""), "wb") as b:
            for p in [q for q in pieces if q.stem == first.stem]:
                with open(p, "rb") as a:
                    shutil.copyfileobj(a, b, 1 << 20)
    tmp = raw / "unpacking"
    shutil.rmtree(tmp, ignore_errors=True)
    for p in sorted(box.glob("*.7z")):
        say(f"unpacking {p.name}, sha256 {sha(p)}")
        with py7zr.SevenZipFile(p) as a:
            a.extractall(tmp)
    tmp.rename(weeks)

    files = sorted(weeks.rglob("VED_*week*.csv"))
    other = sorted(f.name for f in weeks.rglob("*") if f.is_file() and f not in files)
    days = sorted(dt.datetime.strptime(m.group(1), "%m%d%y").date() for f in files if (m := re.search(r"VED_(\d{6})_", f.name)))
    say(f"{len(files)} weekly files, {sum(f.stat().st_size for f in files) / 1e9:.2f} GB; other files: {other or 'none'}")
    if days:
        gaps = [f"{a} -> {b}" for a, b in zip(days, days[1:]) if (b - a).days != 7]
        say(f"weeks from {days[0]} to {days[-1]}; steps that are not 7 days: {gaps or 'none'}; names without a date: {len(files) - len(days)}")
    say("DOWNLOAD READY. No data file was opened. Send this output before 'run'.")


if __name__ == "__main__":
    main()
