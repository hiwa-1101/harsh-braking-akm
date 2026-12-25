# Two-Way Decomposition of Smartphone Harsh-Braking Risk

Code and preregistration records for the paper

> **Two-Way Decomposition of Smartphone Harsh-Braking Risk: A Preregistered Evaluation of Driver-Adjusted Road Effects as a Crash-Free Surrogate** (submitted to *Accident Analysis & Prevention*).
>
> Hiwa Hassanzadeh (University of Raparin, Kurdistan Region, Iraq; corresponding author, hiwa.ahmad@uor.edu.krd) and Sadoon Azizi (University of Kurdistan, Sanandaj, Iran).
>
> Repository: https://github.com/hiwa-1101/harsh-braking-akm

The code splits smartphone harsh braking into a driver effect and a road-segment effect with a penalized Poisson two-way fixed-effects (AKM) model, tests the road effect against future crashes in a preregistered one-shot test, and benchmarks the model against LightGBM, a graph neural network prior, and a driver × road interaction model.

## What is in this repository

| Folder or file | Contents |
|---|---|
| `*.py` (top level) | Every analysis script, in the run order below |
| `data/`, `features/`, `models/`, `eval/` | Shared modules (data loading, segment features, the two-way model and NPMLE, simulations, crash models) |
| `freeze/` | `FREEZE_v1.json` and `FREEZE_v2.json`: sha256 of every result file and every script, written before the paper was drafted |
| `preregistration/` | Analysis plans, plan registries with hashes and time stamps, and the lock records of the test data |
| `results/paper/` | The figures and tables of the paper |
| `verify_repo.py` | Checks that the scripts here are the ones that produced the frozen results |

Raw data, derived data, and the locked test files are **not** included. They are re-created from public sources by the download scripts.

## Data sources

| Source | Content | Access |
|---|---|---|
| CityTrek-14K | 14,000 smartphone trips, 280 drivers, 1 Hz GPS (Philadelphia, Atlanta, Memphis; Jul 2017 to Mar 2019) | Kaggle, `sobhanmoosavi/citytrek-14k` (needs a free Kaggle API token in `%USERPROFILE%\.kaggle\kaggle.json`; never commit this file) |
| OpenStreetMap | Road network and attributes, Geofabrik state extracts | Downloaded by `osm_geofabrik.py`. The paper used extracts downloaded on Dec 22, 2026; Geofabrik replaces them daily, so the graph hashes are listed in the paper's Data and code availability section |
| HPMS 2018 | AADT | Downloaded by `download_datasets.py` |
| PennDOT | Police-reported crashes, Philadelphia, 2016 to 2022 | Downloaded by `download_datasets.py` |
| FARS | Fatal crashes, 2017 to 2022 | Downloaded by `download_datasets.py` |

## Environment

Python 3.12. With conda:

```
conda env create -f environment.yml
conda activate harsh-braking-akm
```

or with pip: `pip install -r requirements.txt`. Install PyTorch separately for your CUDA version (https://pytorch.org). The graph neural network and interaction models were run on an NVIDIA RTX 4080; the other steps run on a CPU.

All scripts default to the project folder `D:\hiwa\IOT02`. Pass `--root <your folder>` to use another one (five scripts have no `--root` option and keep the path at the top of the file instead: `check_step1.py`, `check_gpu_fit.py`, `check_h4d_columns.py`, `h4d_lock.py` and `step3e_mechanism.py`; edit that one line before running them).

## Run order

Run from the project folder. Steps with an event option are run once for definition A (default) and once with `--event brake_B`.

| Step | Command | What it does |
|---|---|---|
| 0 | `python download_datasets.py` | CityTrek-14K, HPMS, PennDOT, FARS |
| 0 | `python osm_geofabrik.py --cities philadelphia` (then atlanta, memphis) | Road graphs for the driven area |
| 1 | `python phase0_overlap.py` | Map matching coverage and driver–segment connectivity |
| 2 | `python phase1_panel.py` | Trip × segment panel, crash and AADT matching |
| 3 | `python step1_build.py`, then `python check_step1.py` | Harsh-braking events A, B, C; development/test split; **locks the 2020–2022 crashes** |
| 4 | `python phase2_akm.py` | Two-way model, ridge version (2a) |
| 5 | `python step2_phase2b.py` (A and B) | Feature and graph prior, simulations (2b) |
| 6 | `python osm_segment_features.py` | Traffic-control and geometry features |
| 7 | `python step2c_phase2c.py` (A and B) | Final model (2c), NPMLE shares, simulations |
| 8 | `python step3a_dev_select.py`, `python step3b_spatial_cv.py` | Selection and cross-validation on development crashes only |
| 9 | `python step3c_final_test.py` | **Registers the plan, then opens the locked crashes once** (H4a, H4b, H4c) |
| 10 | `python step3d_fairness.py`, `python step3e_mechanism.py` | Driver rankings; exploratory crash-type analysis |
| 11 | `python freeze_v1.py` | Freeze v1 |
| 12 | `python phase4a_lgbm.py`, `python phase4a2_ablation.py` (A and B) | LightGBM benchmarks |
| 13 | `python phase4b_gnn.py` (A and B), `python phase4b_gnn.py --sim`, `python phase4b2_ci.py` (A and B) | Graph neural network prior and its intervals |
| 14 | `python phase4c_interact.py --controls`, then `python phase4c_interact.py` (A and B) | Driver × road interaction, controls first |
| 15 | `python phase4x_crash_cv.py` | Exploratory: GNN road effect against development crashes |
| 16 | `python check_h4d_columns.py`, `python h4d_lock.py`, `python h4d_test.py` | Conflict-crash test H4d: lock, register, run once |
| 17 | `python freeze_v2.py` | Freeze v2 |
| 18 | `python make_figures.py` | Figures and tables of the paper (Figures 1 to 7, A1; Tables 4 and 5) |

The registered test scripts (`step3c_final_test.py`, `h4d_test.py`) refuse a second run unless `--force` is given, and a forced run is logged as a rerun.

Files kept for transparency but not used in the paper: `phase4c_v1_backup.py` and `phase4c_v2_backup.py` (earlier registered versions of the interaction model, replaced by v3 as described in the paper), `phase4d_cnn.py` (a 1D-CNN analysis designed but not run), `osm_from_trips.py` (an earlier network download), and `check_gpu_fit.py` (a CPU/GPU agreement check).

## Checking the code against the frozen results

```
python verify_repo.py
```

reports which scripts are identical to the versions hashed in Freeze v1 and v2. `make_figures.py` was edited after Freeze v2 (figure layout and labels only; it reads frozen results and recomputes nothing). In a copy of the full project folder, `python freeze_v2.py --verify` also re-hashes every frozen result file.

## License and citation

Code: MIT License (see `LICENSE`). Data remain under the terms of their providers. If you use this code, please cite the paper (see `CITATION.cff`).
