"""
Download the datasets for the project
"Driver or road? Two-way decomposition of driving risk with smartphone sensing".

Default target folder: D:\\hiwa\\IOT02

Usage (Windows, from a terminal):
    pip install requests tqdm kagglehub osmnx pandas
    python download_datasets.py                    # everything that can be automated
    python download_datasets.py --only citytrek osm
    python download_datasets.py --root E:\\other\\folder
    python download_datasets.py --list             # show what each step does

Steps
  citytrek   CityTrek-14K (Kaggle: sobhanmoosavi/citytrek-14k). Needs a Kaggle API token:
             kaggle.com > Settings > API > "Create New Token", then put kaggle.json in
             %USERPROFILE%\\.kaggle\\kaggle.json
  osm        Drivable street networks of the three study areas from OpenStreetMap (OSMnx)
  phl        Philadelphia police-reported crashes (OpenDataPhilly / PennDOT), 2016-2020 and 2018-2022
  fars       NHTSA FARS fatal crashes 2017-2019 (national), filtered to the three study areas
  fars_test  NHTSA FARS 2020-2022, same filter, kept apart in raw\\crashes\\fars_test for the final test only
  atl        Atlanta-area crashes from the GDOT ArcGIS service (experimental: the service may
             refuse or change; if so, export from the GDOT Crash Data Dashboard by hand)
  aadt       Traffic volume (AADT) per road section, FHWA HPMS 2018, for the three areas
  uah        UAH-DriveSet: the license must be accepted on the website, so this step only
             unpacks the zip once you have downloaded it into raw\\uah_driveset
  phone      STRIDE smartphone-sensor dataset (Khandakar et al., 2025): data from Figshare,
             analysis notebooks from GitHub

Memphis has no open crash-point data that we could find; FARS (fatal crashes) is used there.
Every file that is written is listed with its size and SHA-256 in manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Missing package: run  pip install requests tqdm kagglehub osmnx pandas")

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    tqdm = None

DEFAULT_ROOT = r"D:\hiwa\IOT02"

# Approximate study-area boxes (lon_min, lat_min, lon_max, lat_max) around the three
# CityTrek-14K cities. Recompute them from the trajectories once CityTrek is downloaded.
STUDY_AREAS = {
    "philadelphia": (-75.30, 39.86, -74.95, 40.14),
    "atlanta": (-84.65, 33.50, -84.10, 34.05),
    "memphis": (-90.20, 34.95, -89.70, 35.30),
}

# Places passed to OSMnx (county level, so suburbs driven in CityTrek are covered).
OSM_PLACES = {
    "philadelphia": ["Philadelphia County, Pennsylvania, USA"],
    "atlanta": ["Fulton County, Georgia, USA", "DeKalb County, Georgia, USA"],
    "memphis": ["Shelby County, Tennessee, USA"],
}

PHL_CRASH_URLS = {
    # From opendataphilly.org/datasets/crashes (City of Philadelphia License)
    "phl_crashes_2016_2020.csv": "https://hub.arcgis.com/api/v3/datasets/e703eb63ec484aa6beae1268372efa53_0/downloads/data?format=csv&spatialRefId=3857&where=1%3D1",
    "phl_crashes_2018_2022.csv": "https://hub.arcgis.com/api/v3/datasets/579eaad27cd8473e97fd6851c6b43de0_0/downloads/data?format=csv&spatialRefId=3857&where=1%3D1",
}

FARS_YEARS = (2017, 2018, 2019)  # CityTrek-14K covers July 2017 - March 2019
FARS_URL = "https://static.nhtsa.gov/nhtsa/downloads/FARS/{y}/National/FARS{y}NationalCSV.zip"

GDOT_CRASH_LAYER = "https://egis.dot.ga.gov/arcgis/rest/services/FCRS/MapServer/6/query"

HPMS_LAYER = "https://geo.dot.gov/server/rest/services/Hosted/{state}_2018_PR/FeatureServer/0"
HPMS_STATES = {"philadelphia": "Pennsylvania", "atlanta": "Georgia", "memphis": "Tennessee"}

UAH_PAGE ="http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/"

PHONE_REPO = "https://github.com/naznine/Harnessing-Smartphone-Sensors-for-Enhanced-Road-Safety-A-Comprehensive-Dataset-and-Review"
PHONE_FIGSHARE_ID = 25460755  # STRIDE dataset, "Road Data.zip" (~94 MB)

USER_AGENT = "IOT02-dataset-downloader/1.0 (research)"


# --------------------------------------------------------------------------- helpers

class Manifest:
    def __init__(self, root: Path):
        self.path = root / "manifest.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def add(self, file: Path, root: Path, source: str, note: str = "") -> None:
        rel = str(file.relative_to(root))
        self.data[rel] = {
            "source": source,
            "bytes": file.stat().st_size,
            "sha256": sha256(file),
            "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": note,
        }
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url: str, dest: Path, retries: int = 4, timeout: int = 120) -> Path:
    """Stream a URL to dest, resuming nothing but retrying with back-off. Skips if dest exists."""
    if dest.exists() and dest.stat().st_size > 0:
        log(f"exists, skipped: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout,
                              headers={"User-Agent": USER_AGENT}) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0)) or None
                bar = tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) if tqdm else None
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            if bar is not None:
                                bar.update(len(chunk))
                if bar is not None:
                    bar.close()
            if tmp.stat().st_size == 0:
                raise IOError("empty response")
            tmp.replace(dest)
            log(f"saved: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        except Exception as e:  # noqa: BLE001
            wait = 5 * attempt
            log(f"attempt {attempt}/{retries} failed for {dest.name}: {e}. Retrying in {wait}s")
            time.sleep(wait)
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"could not download {url}")


def in_box(lon: float, lat: float, box: tuple[float, float, float, float]) -> bool:
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


# --------------------------------------------------------------------------- steps

def step_citytrek(root: Path, man: Manifest) -> None:
    out = root / "raw" / "citytrek14k"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        log("CityTrek-14K already present, skipped")
        return
    slug = "sobhanmoosavi/citytrek-14k"
    try:
        import kagglehub  # type: ignore
        cache = Path(kagglehub.dataset_download(slug))
        log(f"kagglehub cache: {cache}")
        for p in cache.rglob("*"):
            if p.is_file():
                target = out / p.relative_to(cache)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
    except Exception as e:  # noqa: BLE001
        log(f"kagglehub failed ({e}); trying the kaggle package")
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(slug, path=str(out), unzip=True, quiet=False)
        except Exception as e2:  # noqa: BLE001
            log("CityTrek-14K could not be downloaded automatically: " + str(e2))
            log("Put your Kaggle token in %USERPROFILE%\\.kaggle\\kaggle.json, or download by hand from")
            log("https://www.kaggle.com/datasets/sobhanmoosavi/citytrek-14k  and unzip into " + str(out))
            return
    for f in out.rglob("*"):
        if f.is_file():
            man.add(f, root, f"kaggle:{slug}")
    log(f"CityTrek-14K saved in {out}")


def step_osm(root: Path, man: Manifest) -> None:
    try:
        import osmnx as ox  # type: ignore
    except ImportError:
        log("osmnx not installed: pip install osmnx   (skipping OSM step)")
        return
    out = root / "raw" / "osm"
    out.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(root / "cache" / "osmnx")
    for city, places in OSM_PLACES.items():
        gml = out / f"{city}_drive.graphml"
        if gml.exists():
            log(f"exists, skipped: {gml.name}")
            continue
        log(f"OSM drive network for {city}: {places}")
        G = ox.graph_from_place(places, network_type="drive", simplify=True)
        ox.save_graphml(G, gml)
        man.add(gml, root, "OpenStreetMap via OSMnx", note="; ".join(places))
        gpkg = out / f"{city}_drive.gpkg"
        ox.save_graph_geopackage(G, gpkg)
        man.add(gpkg, root, "OpenStreetMap via OSMnx", note="edges = road segments")
        log(f"{city}: {len(G.nodes):,} nodes, {len(G.edges):,} edges")


def step_phl(root: Path, man: Manifest) -> None:
    out = root / "raw" / "crashes" / "philadelphia"
    for name, url in PHL_CRASH_URLS.items():
        try:
            f = download(url, out / name)
            man.add(f, root, url, note="City of Philadelphia License; PennDOT police-reported crashes")
        except RuntimeError as e:
            log(str(e) + "  -> download by hand from https://opendataphilly.org/datasets/crashes/")


FARS_TEST_YEARS = (2020, 2021, 2022)  # after all CityTrek driving: held out for the final test only


def step_fars_test(root: Path, man: Manifest) -> None:
    step_fars(root, man, FARS_TEST_YEARS, "fars_test")


def step_fars(root: Path, man: Manifest, years=FARS_YEARS, folder: str = "fars") -> None:
    import csv
    FARS_YEARS = years  # noqa: N806  (local: the years this call filters)
    raw = root / "raw" / "crashes" / folder
    boxes = {c: study_box(root, c) for c in STUDY_AREAS}  # data-driven boxes once phase 0 has run
    rows_by_city: dict[str, list[dict]] = {c: [] for c in STUDY_AREAS}
    header: list[str] | None = None
    for y in FARS_YEARS:
        url = FARS_URL.format(y=y)
        try:
            z = download(url, raw / f"FARS{y}NationalCSV.zip")
            man.add(z, root, url, note="NHTSA FARS, fatal crashes only")
        except RuntimeError as e:
            log(str(e) + "  -> https://www.nhtsa.gov/file-downloads?p=nhtsa/downloads/FARS/")
            continue
        with zipfile.ZipFile(z) as zf:
            acc = [n for n in zf.namelist() if Path(n).name.lower() == "accident.csv"]
            if not acc:
                log(f"no accident.csv inside {z.name}; skipped")
                continue
            with zf.open(acc[0]) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1"))
                for r in reader:
                    try:
                        lat, lon = float(r["LATITUDE"]), float(r["LONGITUD"])
                    except (KeyError, ValueError):
                        continue
                    for city, box in boxes.items():
                        if in_box(lon, lat, box):
                            r["YEAR_FILE"] = str(y)
                            rows_by_city[city].append(r)
                            if header is None:
                                header = list(r.keys())
    if header is None:
        log("FARS: nothing filtered")
        return
    for city, rows in rows_by_city.items():
        f = raw / f"fars_{city}_{FARS_YEARS[0]}_{FARS_YEARS[-1]}.csv"
        log(f"FARS {city} box {tuple(round(b, 3) for b in boxes[city])}")
        cols = list(header)
        for r in rows:  # later years can add columns; keep them, in first-seen order
            cols += [k for k in r.keys() if k not in cols]
        with f.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        man.add(f, root, "derived from FARS national files", note=f"bbox {boxes[city]}")
        log(f"FARS {city}: {len(rows)} fatal crashes")


def step_atl(root: Path, man: Manifest) -> None:
    out = root / "raw" / "crashes" / "atlanta"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "gdot_crashes_atlanta_bbox.geojson"
    if dest.exists():
        log(f"exists, skipped: {dest.name}")
        return
    box = STUDY_AREAS["atlanta"]
    features, offset, page = [], 0, 1000
    params = {
        "where": "1=1",
        "geometry": f"{box[0]},{box[1]},{box[2]},{box[3]}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "outSR": "4326",
        "f": "geojson",
        "resultRecordCount": str(page),
    }
    try:
        while True:
            params["resultOffset"] = str(offset)
            r = requests.get(GDOT_CRASH_LAYER, params=params, timeout=120,
                             headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            js = r.json()
            if "error" in js:
                raise RuntimeError(js["error"])
            batch = js.get("features", [])
            features.extend(batch)
            log(f"GDOT: {len(features):,} crashes so far")
            if len(batch) < page:
                break
            offset += page
            time.sleep(0.5)
    except Exception as e:  # noqa: BLE001
        log(f"GDOT service failed: {e}")
        log("Export Atlanta crashes by hand from the GDOT Crash Data Dashboard: "
            "https://dot.ga.gov/GDOT/Pages/CrashReporting.aspx  into " + str(out))
        if not features:
            return
    dest.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    man.add(dest, root, GDOT_CRASH_LAYER, note=f"bbox {box}; experimental, check completeness")


def arcgis_bbox_geojson(layer_url: str, box: tuple[float, float, float, float], out_fields: str,
                        page: int = 2000, tries: int = 4) -> list[dict]:
    """Page through an ArcGIS FeatureServer layer inside a lon/lat box; returns GeoJSON features."""
    feats, offset = [], 0
    params = {
        "where": "1=1",
        "geometry": f"{box[0]},{box[1]},{box[2]},{box[3]}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": out_fields,
        "outSR": "4326",
        "orderByFields": "objectid",
        "f": "geojson",
        "resultRecordCount": str(page),
    }
    while True:
        params["resultOffset"] = str(offset)
        for attempt in range(1, tries + 1):
            try:
                r = requests.get(f"{layer_url}/query", params=params, timeout=180,
                                 headers={"User-Agent": USER_AGENT})
                r.raise_for_status()
                js = r.json()
                if "error" in js:
                    raise RuntimeError(js["error"])
                break
            except Exception as e:  # noqa: BLE001
                if attempt == tries:
                    raise
                log(f"  page at {offset} failed ({type(e).__name__}); retry {attempt}")
                time.sleep(min(10 * attempt, 60))
        batch = js.get("features", [])
        feats.extend(batch)
        log(f"  {len(feats):,} features")
        if len(batch) < page:
            return feats
        offset += page
        time.sleep(0.3)


AADT_TILES = 4


def arcgis_tiled(layer_url: str, box: tuple[float, float, float, float], out_fields: str, n: int) -> list[dict]:
    """Same query split into n x n smaller boxes with smaller pages; duplicates removed by objectid."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) / n, (y1 - y0) / n
    seen, feats = set(), []
    for i in range(n):
        for j in range(n):
            sub = (x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy)
            log(f"  box {i * n + j + 1}/{n * n}")
            for f in arcgis_bbox_geojson(layer_url, sub, out_fields, page=1000, tries=8):
                oid = (f.get("properties") or {}).get("objectid")
                if oid is None or oid not in seen:
                    seen.add(oid)
                    feats.append(f)
    return feats


def study_box(root: Path, city: str) -> tuple[float, float, float, float]:
    """Use the data-driven box from phase 0 if it exists (padded by ~2 km), else the default."""
    f = root / "results" / "phase0" / "study_areas.csv"
    if f.exists():
        import csv
        with f.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["city"] == city:
                    pad = 0.02
                    return (float(r["lon_min"]) - pad, float(r["lat_min"]) - pad,
                            float(r["lon_max"]) + pad, float(r["lat_max"]) + pad)
    return STUDY_AREAS[city]


def step_aadt(root: Path, man: Manifest) -> None:
    out = root / "raw" / "traffic_aadt"
    out.mkdir(parents=True, exist_ok=True)
    fields = ("objectid,year_record,state_code,county_code,route_id,route_name,begin_point,end_point,"
              "f_system,facility_type,through_lanes,speed_limit,aadt,aadt_single_unit,aadt_combination,"
              "urban_code,ownership")
    for city, state in HPMS_STATES.items():
        dest = out / f"hpms2018_{city}.geojson"
        if dest.exists():
            log(f"exists, skipped: {dest.name}")
            continue
        layer = HPMS_LAYER.format(state=state)
        box = study_box(root, city)
        log(f"HPMS 2018 {state} for {city}, box {tuple(round(b, 3) for b in box)}")
        try:
            feats = arcgis_bbox_geojson(layer, box, fields)
        except Exception as e:  # noqa: BLE001
            log(f"whole box failed ({type(e).__name__}); retrying in {AADT_TILES}x{AADT_TILES} smaller boxes")
            try:
                feats = arcgis_tiled(layer, box, fields, AADT_TILES)
            except Exception as e2:  # noqa: BLE001
                log(f"HPMS {state} failed: {type(e2).__name__}: {str(e2)[:200]}")
                log("run the same command again later (finished cities are skipped), or download by hand: "
                    "https://highways.dot.gov/policy/data-programs/hpms/2018-hpms-public-release")
                continue
        dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
        with_aadt = sum(1 for f in feats if (f.get("properties") or {}).get("aadt"))
        man.add(dest, root, layer, note=f"FHWA HPMS 2018 public release; bbox {box}")
        log(f"{city}: {len(feats):,} road sections, {with_aadt:,} with AADT")


def step_uah(root: Path, man: Manifest) -> None:
    out = root / "raw" / "uah_driveset"
    out.mkdir(parents=True, exist_ok=True)
    zips = list(out.glob("*.zip"))
    if not zips:
        log("UAH-DriveSet needs its license accepted on the website (non-commercial research only).")
        log(f"1) open {UAH_PAGE}")
        log(f"2) accept the license, download the zip, put it in {out}")
        log("3) run:  python download_datasets.py --only uah   (this unpacks and registers it)")
        return
    for z in zips:
        target = out / z.stem
        if not target.exists():
            log(f"unpacking {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
        man.add(z, root, UAH_PAGE, note="license: non-commercial, no redistribution")


def step_phone(root: Path, man: Manifest) -> None:
    out = root / "raw" / "smartphone_road_safety"
    # The data itself is on Figshare (STRIDE dataset); the GitHub repo holds only notebooks.
    api = f"https://api.figshare.com/v2/articles/{PHONE_FIGSHARE_ID}"
    try:
        meta = requests.get(api, timeout=60, headers={"User-Agent": USER_AGENT}).json()
        for fi in meta.get("files", []):
            z = download(fi["download_url"], out / "data" / fi["name"])
            man.add(z, root, fi["download_url"],
                    note=f"Figshare doi:10.6084/m9.figshare.{PHONE_FIGSHARE_ID} ({meta.get('title', '')})")
            if z.suffix.lower() == ".zip" and not (out / "data" / z.stem).exists():
                log(f"unpacking {z.name}")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(out / "data" / z.stem)
    except Exception as e:  # noqa: BLE001
        log(f"Figshare download failed: {e}")
        log(f"download by hand from https://doi.org/10.6084/m9.figshare.{PHONE_FIGSHARE_ID} into {out / 'data'}")
    for branch in ("main", "master"):
        url = f"{PHONE_REPO}/archive/refs/heads/{branch}.zip"
        try:
            z = download(url, out / f"repo_{branch}.zip")
        except RuntimeError:
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        man.add(z, root, url, note="Khandakar et al. 2025, Scientific Data, doi:10.1038/s41597-024-04193-0")
        return
    log(f"could not fetch the GitHub archive; clone by hand: git clone {PHONE_REPO}")


STEPS = {
    "citytrek": step_citytrek,
    "osm": step_osm,
    "phl": step_phl,
    "fars": step_fars,
    "fars_test": step_fars_test,
    "atl": step_atl,
    "aadt": step_aadt,
    "uah": step_uah,
    "phone": step_phone,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help=f"target folder (default {DEFAULT_ROOT})")
    ap.add_argument("--only", nargs="+", choices=list(STEPS), help="run only these steps")
    ap.add_argument("--list", action="store_true", help="print the step descriptions and exit")
    args = ap.parse_args()
    if args.list:
        print(__doc__)
        return
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    man = Manifest(root)
    failed = []
    for name in args.only or list(STEPS):
        log(f"=== {name} ===")
        try:
            STEPS[name](root, man)
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            log(f"step {name} failed: {e}")
    log(f"done. manifest: {man.path}")
    if failed:
        log("steps that failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
