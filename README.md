# Drivers First, Roads Only with Dense Data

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

Python 3.12. `conda env create -f environment.yml` or `pip install -r requirements.txt`. Scripts default to `D:\hiwa\IOT02`; most accept `--root <your folder>`.

## Earlier material

`docs/README_two_way_model.md` describes the two-way model, the machine-learning benchmarks, and the tests of 23 and 24 December 2026. They are summarized in Appendix A of the paper. That file calls the CityTrek-14K trips smartphone trips; this is wrong. The dataset page says that they were recorded by devices installed in the vehicles.

## License and citation

Code: MIT License (see `LICENSE`). Please cite the paper (see `CITATION.cff`).
