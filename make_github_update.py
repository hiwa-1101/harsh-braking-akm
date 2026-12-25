"""
Command 213 - copy everything the paper needs into a clone of the GitHub repository. Copies only; it does not commit or push.

First:   git clone https://github.com/hiwa-1101/harsh-braking-akm D:\\hiwa\\github_akm
Usage (from D:\\hiwa\\IOT02):   python make_github_update.py --repo D:\\hiwa\\github_akm
Crash records, trip tables, and other data are never copied.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = """check177_road_only.py check178_teacher.py check180_audit.py check182_ladder.py check184_reliability.py confirm_test.py download_confirm.py
reproduce_confirm.py post_confirm_diagnostics.py check199_drivers.py check200_driver_fair.py check201_source.py ved_test.py ved_test_draft1.py
check_ved_refactor.py make_ved_package.py download_ved.py post_ved_check.py make_figures_v3.py make_github_update.py""".split()
RESULTS = {                                   # folder in results -> file patterns; reports, hashes and weights only
    "check177": ["*.txt"], "check178": ["*.txt", "check178_weights.csv"], "check180": ["*.txt"], "check182": ["*.txt"], "check184": ["*.txt"],
    "check199": ["*.txt"], "check200": ["*.txt"], "check201": ["*.txt"], "confirm": ["*.txt", "freeze.json"], "post_confirm": ["*.txt"],
    "ved": ["*.txt", "freeze.json"], "ved_post": ["*.txt"], "figures": ["figure_[1-6].png"]}
PLANS = ["OSF_plan_final.pdf", "OSF_plan_final.docx", "OSF_plan_final.md", "VED_plan.pdf", "VED_plan.docx"]
LIMIT = 5_000_000

README = """# Drivers First, Roads Only with Dense Data

Code, registered plans, and reports for the paper

> **Drivers First, Roads Only with Dense Data: What Harsh Braking from a Small Fleet Can Tell** (manuscript in preparation).
>
> Hiwa Hassanzadeh (University of Raparin, Kurdistan Region, Iraq; corresponding author, hiwa.ahmad@uor.edu.krd) and Sadoon Azizi (University of Kurdistan, Sanandaj, Iran).

**Question.** What can harsh braking from a small fleet tell us, something about the road or something about the driver?

**Answer.** A car's score holds on roads and trips it was not scored on, with a road reference borrowed from other cities. A road map from the same kind of data is weaker than counting traffic signals. Roads become repeatable only with many harsh brakes each.

## The two registered tests

| Test | Data | Registration | Script | Report |
|---|---|---|---|---|
| 1. Roads | New crashes: Philadelphia 2023-2025, Atlanta 2020-2024 | https://doi.org/10.17605/OSF.IO/BR4Q6 | `confirm_test.py` | `results/confirm/confirmatory_report.txt` |
| 2. Drivers | Vehicle Energy Dataset, Ann Arbor | https://doi.org/10.17605/OSF.IO/PE3Z2 | `ved_test.py` | `results/ved/ved_confirmatory_report.txt` |

Both scripts were registered before the test files were downloaded and were run once. Do not edit them: they check their own sha256.

## Correction of an earlier result

The first version of this project reported that adjusting roads for drivers improved crash prediction by about 200 log-likelihood points (hypothesis H4a, 23 December 2026). The comparison model had not converged. Once it converged, the gain disappeared: -6.8 [-22.2, 8.8] and -3.5 [-14.8, 8.2]. The earlier claim is withdrawn. See Appendix A of the paper and `results/post_confirm/`.

## Run order

Steps 0 to 6 of `docs/README_two_way_model.md` build the trip and road tables of the three CityTrek cities. Then:

| Step | Command | What it does |
|---|---|---|
| 1 | `check177_road_only.py` to `check184_reliability.py` | Exploration on known data, before Test 1 |
| 2 | `confirm_test.py prepare`, `rehearse` | Freeze the rules of Test 1 |
| 3 | `download_confirm.py`, then `confirm_test.py run` | Test 1, once |
| 4 | `reproduce_confirm.py`, `post_confirm_diagnostics.py` | Reproduction, correction of H4a, checks after Test 1 |
| 5 | `check199_drivers.py`, `check200_driver_fair.py`, `check201_source.py` | Exploration of the driver score, no crash data |
| 6 | `ved_test.py prepare`, `rehearse` | Freeze the road reference and rehearse Test 2 |
| 7 | `download_ved.py`, then `ved_test.py run` | Test 2, once |
| 8 | `post_ved_check.py` | Reproduction and one check after Test 2 (not registered) |
| 9 | `make_figures_v3.py` | Figures 1 to 6, read from the saved reports |

`ved_test_draft1.py` and `check_ved_refactor.py` document a code review made before registration; the comparison refers to the version of `ved_test.py` before its last change. `make_ved_package.py` packs the files that were registered.

## Data

No crash records or trip-level tables are redistributed. The download scripts fetch them from the providers.

| Source | Content | License or terms |
|---|---|---|
| CityTrek-14K (Kaggle, `sobhanmoosavi/citytrek-14k`) | Trips from devices installed in cars, 280 drivers, three cities | CC BY-NC-SA 4.0, non-commercial research |
| VED (https://github.com/gsoh/VED) | OBD-II trips, Ann Arbor | Apache 2.0 |
| PennDOT | Crashes, Philadelphia | Provider's terms |
| Atlanta Regional Commission open data hub | Crashes 2020-2024 | CC BY 4.0 (hub statement) |
| OpenStreetMap contributors | Streets, signals, signs | ODbL |
| HPMS 2018 (FHWA) | Traffic volume | Public |

## Environment

Python 3.12. `conda env create -f environment.yml` or `pip install -r requirements.txt`. Scripts default to `D:\\\\hiwa\\\\IOT02`; most accept `--root <your folder>`.

## Earlier material

`docs/README_two_way_model.md` describes the two-way model, the machine-learning benchmarks, and the tests of 23 and 24 December 2026. They are summarized in Appendix A of the paper. That file calls the CityTrek-14K trips smartphone trips; this is wrong. The dataset page says that they were recorded by devices installed in the vehicles.

## License and citation

Code: MIT License (see `LICENSE`). Please cite the paper (see `CITATION.cff`).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    repo = Path(ap.parse_args().repo).resolve()
    if not (repo / ".git").exists() or not (repo / "step1_build.py").exists():
        sys.exit(f"{repo} is not a clone of harsh-braking-akm.")
    if repo == ROOT:
        sys.exit("The clone must be a separate folder.")
    jobs, missing = [], []
    for f in CODE:
        (jobs if (ROOT / f).exists() else missing).append((ROOT / f, repo / f) if (ROOT / f).exists() else f)
    for folder, patterns in RESULTS.items():
        for p in patterns:
            found = sorted((ROOT / "results" / folder).glob(p))
            jobs += [(f, repo / "results" / folder / f.name) for f in found]
            if not found:
                missing.append(f"results\\{folder}\\{p}")
    for f in PLANS:
        hit = next((d / f for d in (ROOT, ROOT / "results" / "confirm", ROOT / "results" / "ved") if (d / f).exists()), None)
        jobs.append((hit, repo / "registration" / f)) if hit else missing.append(f)
    big = [str(a) for a, _ in jobs if a.stat().st_size > LIMIT]
    if big:
        sys.exit(f"Unexpectedly large, nothing copied: {big}")
    for a, b in jobs:
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a, b)
    old = repo / "docs" / "README_two_way_model.md"
    if not old.exists():
        old.parent.mkdir(exist_ok=True)
        shutil.copy2(repo / "README.md", old)
    (repo / "README.md").write_text(README.replace("\\\\", "\\"), encoding="utf-8", newline="\n")
    c = (repo / "CITATION.cff").read_text(encoding="utf-8")
    c = c.replace("Two-Way Decomposition of Smartphone Harsh-Braking Risk: code and preregistration records", "Drivers First, Roads Only with Dense Data: code, registered plans, and reports")
    c = c.replace("Two-Way Decomposition of Smartphone Harsh-Braking Risk: A Preregistered Evaluation of Driver-Adjusted Road Effects as a Crash-Free Surrogate",
                  "Drivers First, Roads Only with Dense Data: What Harsh Braking from a Small Fleet Can Tell")
    c = c.replace("Accident Analysis & Prevention (submitted)", "Manuscript in preparation")
    (repo / "CITATION.cff").write_text(c, encoding="utf-8", newline="\n")
    req = repo / "requirements.txt"
    if "py7zr" not in req.read_text(encoding="utf-8"):
        with open(req, "a", encoding="utf-8", newline="\n") as f:
            f.write("\npy7zr\n")
    # git must not change line endings of files whose sha256 is registered
    lines = sorted({"/" + b.relative_to(repo).as_posix() + " -text" for _, b in jobs})
    att = repo / ".gitattributes"
    have = att.read_text(encoding="utf-8").splitlines() if att.exists() else []
    att.write_text("\n".join(have + [x for x in lines if x not in have]) + "\n", encoding="utf-8", newline="\n")
    print(f"copied {len(jobs)} files to {repo}")
    for m in missing:
        print(f"   NOT FOUND: {m}")
    print("Nothing was committed or pushed. Look at 'git status' first." if not missing else "Send this list before you commit.")


if __name__ == "__main__":
    main()
