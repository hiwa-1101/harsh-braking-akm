"""
Command 193 - download the two registered crash files (run only AFTER the OSF registration).

Philadelphia  PennDOT crash tables 2023, 2024, 2025. County files are tried first; if their address
              differs, the statewide file of the same year is used and cut to county 67 (Philadelphia).
Atlanta       every record of ARC layer AllCrashes_2020_2024, read page by page from its public service.

Prints only file names, sizes, column names and total row counts: no crash record and no result.
Writes to raw\\confirm\\ and logs every file with time and sha256 in results\\confirm\\download_log.txt.
Safe to run again: finished files are kept.   Usage (from D:\\hiwa\\IOT02):   python download_confirm.py
"""
import argparse
import csv
import hashlib
import io
import sys
import time
import zipfile
from pathlib import Path

import requests

BASE = ["https://gis.penndot.pa.gov/gishub/crashZip", "https://gis.penndot.gov/gishub/crashZip"]
LAYER = "https://services1.arcgis.com/Ug5xGQbHsD8zuZzM/arcgis/rest/services/Crashes2020_2024/FeatureServer/0"
YEARS, PHILADELPHIA = (2023, 2024, 2025), "67"
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (academic research; University of Raparin)"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest):
    """Download to a temporary file; True only for a complete, valid zip."""
    tmp = dest.with_suffix(".part")
    try:
        with S.get(url, stream=True, timeout=120) as r:
            if r.status_code != 200:
                print(f"   not at {url} (status {r.status_code})")
                return False
            with open(tmp, "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
    except requests.RequestException as e:
        print(f"   {type(e).__name__} for {url}")
        return False
    if not zipfile.is_zipfile(tmp):
        tmp.unlink()
        print(f"   no zip file at {url}")
        return False
    tmp.replace(dest)
    return True


def crash_table(zpath, dest, only_county):
    """Write the CRASH table (the one with CRN and DEC_LATITUDE) of a PennDOT zip, unchanged except for the county cut."""
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with z.open(name) as raw:
                t = io.TextIOWrapper(raw, encoding="latin-1", newline="")
                rd = csv.reader(t)
                head = next(rd, [])
                cols = [c.replace("ï»¿", "").strip().upper() for c in head]
                if "DEC_LATITUDE" not in cols or "CRN" not in cols:
                    continue
                k, n = cols.index("COUNTY") if "COUNTY" in cols else None, 0
                if only_county and k is None:
                    sys.exit(f"{name}: no COUNTY column; stopped.")
                tmp = dest.with_suffix(".part")
                with open(tmp, "w", encoding="latin-1", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(cols)
                    for row in rd:
                        if not row or (only_county and row[k].strip().zfill(2) != PHILADELPHIA):
                            continue
                        w.writerow(row)
                        n += 1
                if n == 0:
                    tmp.unlink()
                    sys.exit(f"{name}: no Philadelphia row found; stopped.")
                tmp.replace(dest)
                return name, n, cols
    return None


def philadelphia(root, log):
    zdir, out = root / "raw" / "confirm" / "zip", root / "raw" / "confirm" / "philadelphia"
    for y in YEARS:
        dest = out / f"penndot_philadelphia_crash_{y}.csv"
        if dest.exists():
            print(f"Philadelphia {y}: already here")
            continue
        print(f"Philadelphia {y}: downloading")
        tries = [(f"{b}/{p}", False) for b in BASE for p in (f"County/Philadelphia/Philadelphia_{y}.zip", f"County/Philadelphia_{y}.zip")]
        tries += [(f"{b}/Statewide/Statewide_{y}.zip", True) for b in BASE]
        for url, state in tries:
            z = zdir / url.rsplit("/", 1)[1]
            if z.exists() or fetch(url, z):
                r = crash_table(z, dest, state)
                if r is None:
                    print(f"   {z.name} has no crash table; trying the next address")
                    continue
                log(f"Philadelphia {y} | {url} | table {r[0]} | {'cut to county 67 | ' if state else ''}{r[1]:,} rows | sha256 {sha(dest)}")
                print(f"   columns: {', '.join(c for c in r[2] if c in ('CRN', 'CRASH_YEAR', 'COUNTY', 'DEC_LATITUDE', 'DEC_LONGITUDE'))}")
                break
        else:
            print(f"   Philadelphia {y} was NOT downloaded; send this output")


def query(**p):
    for k in range(8):
        try:
            r = S.get(f"{LAYER}/query", params={"f": "json", **p}, timeout=120)
            r.raise_for_status()
            j = r.json()
            if "error" not in j:
                return j
            msg = str(j["error"])[:150]
        except (requests.RequestException, ValueError) as e:
            msg = type(e).__name__
        print(f"   waiting, the service answered: {msg}")
        time.sleep(5 * (k + 1))
    sys.exit("The Atlanta service did not answer. Nothing was saved for Atlanta; run the script again later.")


def atlanta(root, log):
    dest = root / "raw" / "confirm" / "atlanta" / "arc_crashes_2020_2024.csv"
    if dest.exists():
        print("Atlanta: already here")
        return
    total = query(where="1=1", returnCountOnly="true")["count"]
    print(f"Atlanta: {total:,} records, read 2,000 at a time")
    tmp, last, n, names, t0 = dest.with_suffix(".part"), -1, 0, None, time.time()
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        while True:
            j = query(where=f"OBJECTID > {last}", outFields="*", returnGeometry="false", orderByFields="OBJECTID ASC", resultRecordCount=2000)
            rows = [x["attributes"] for x in j.get("features", [])]
            if not rows:
                break
            if names is None:
                names = list(rows[0])
                w = csv.DictWriter(f, fieldnames=names)
                w.writeheader()
            w.writerows(rows)
            last, n = rows[-1]["OBJECTID"], n + len(rows)
            if (n // 2000) % 25 == 0:
                print(f"   {n:,} of {total:,} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if n != total:
        sys.exit(f"Atlanta: got {n:,} records, expected {total:,}. The file was not accepted; run the script again.")
    tmp.replace(dest)
    log(f"Atlanta 2020-2024 | {LAYER} | {n:,} rows | sha256 {sha(dest)}")
    print(f"   columns: {', '.join(names)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\hiwa\IOT02")
    root = Path(ap.parse_args().root)
    u = root / "results" / "confirm" / "OSF_URL.txt"
    if not u.exists() or "osf.io/br4q6" not in u.read_text(encoding="utf-8", errors="replace"):
        sys.exit("results\\confirm\\OSF_URL.txt must hold https://osf.io/br4q6 first. Nothing was downloaded.")
    for d in ("zip", "philadelphia", "atlanta"):
        (root / "raw" / "confirm" / d).mkdir(parents=True, exist_ok=True)

    def log(t):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} | {t}"
        print("   saved: " + t)
        with open(root / "results" / "confirm" / "download_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    philadelphia(root, log)
    atlanta(root, log)
    print("\nFILES")
    for c, want in (("philadelphia", 3), ("atlanta", 1)):
        fs = sorted((root / "raw" / "confirm" / c).glob("*.csv"))
        for f in fs:
            print(f"   {c}: {f.name}  {f.stat().st_size / 1e6:.1f} MB")
        print(f"   {c}: {len(fs)} of {want} files -> {'OK' if len(fs) == want else 'NOT COMPLETE'}")
    print("Do not start 'confirm_test.py run' yet. Send this output first.")


if __name__ == "__main__":
    main()
