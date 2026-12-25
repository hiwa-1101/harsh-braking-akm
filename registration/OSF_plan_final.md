# Harsh-braking maps against traffic signals: preregistered test on new crash data

Registration version, 25 December 2026. After registration nothing here changes; any deviation is reported as a deviation.

Authors: Hiwa Hassanzadeh, Sadoon Azizi

## 1. Question

Harsh-braking maps are used to find dangerous roads. Do they rank roads by crash risk better than a list of traffic signals, which needs no driving data at all?

## 2. What the authors already know

- The idea, rules and thresholds were developed on Philadelphia police-reported crashes from 2016 to 2019. Those results are exploratory.
- Philadelphia crashes from 2020 to 2022 were opened in two earlier tests (23 and 24 December 2026) and are not confirmatory evidence here.
- In the first of those tests the comparison model had not converged, so its reported advantage for driver adjustment (+190 log-likelihood points) is not valid. On development data the advantage fell from +246.0 to +5.9 (definition A) and from +269.0 to +4.1 (definition B) once the model converged. The paper will report the error and a corrected value.
- Fatal crashes in the Atlanta area from 2017 to 2022 (FARS) were analysed earlier. The authors have not analysed non-fatal Atlanta crashes.
- Before this plan was written, only the public description page, its preview image and the column list of the Atlanta file were seen. No record, table or chart was opened.
- Exploratory result behind H1 (Philadelphia 2016 to 2019, top 10% of road length): signals per km held 25.4% of crashes; AADT x braking weights held 20.1% (A) and 20.7% (B).
- Different drivers share only part of a segment's extra spread in braking: 31% [24%, 40%] for A and 36% [28%, 45%] for B over all driven segments (interval of the shared part, total held fixed). These data cannot show that a segment's own braking is unrelated to crashes, and no such claim will be made.

## 3. Data

| | Philadelphia | Atlanta |
|---|---|---|
| Test crashes | Police-reported, 2023 to 2025 | Police-reported, 2020 to 2024 |
| Source | PennDOT, county crash tables | Atlanta Regional Commission open data, "Crashes 2020-2024", layer AllCrashes_2020_2024 (1,074,688 records, updated 20 November 2025) |
| Severity | All severities in the file | All severities in the file (a KABCO severity column exists) |
| Crash identifier | CRN | None in the public layer, so repeated records cannot be identified. The number of rows that are identical in every public column will be reported |
| Licence | PennDOT open data | ARC states that data it publishes on its hub are under CC BY 4.0 (hub "About" page, read 25 December 2026). The item page itself names no licence, so ARC was asked to confirm by email on 25 December 2026 |
| Crash records opened before registration? | No | No |
| Braking data | CityTrek-14K, 100 drivers, 5,000 trips | CityTrek-14K, 100 drivers, 5,000 trips |

Definition A: speed falls by at least 10 km/h in 1 s. Definition B: at least 18 km/h over 2 s.

**Segments.** Segments with at least one driver x segment x period cell of 20 m or more, excluding OpenStreetMap motorways and all ramps ("link" classes). Reason: the earlier Philadelphia file held almost no freeway crashes. The exclusion applies to both cities whatever the new files contain. Philadelphia: inside the city. Atlanta: segment midpoint in a county with at least 100 crashes in every year of the file. A county with fewer is treated as not covered, because a few stray records would otherwise make its roads look crash-free. Counties left out are listed.

**Crash matching.** Each crash is matched to the nearest road of any class within 20 m. Freeway and ramp crashes are removed after matching, so they are never moved to a side street.

## 4. Rules compared

No rule in H1 or H2 uses crash data.

- **Signals:** log(OpenStreetMap signals within 20 m of the segment + 0.01) minus log(segment length)
- **Braking weights:** log(AADT) + road features x weights learned from braking in the same city (road-only model, converged, weights frozen)
- **Braking map:** log(harsh brakes on the segment + 0.01) minus log(segment length)

## 5. Hypotheses

Statistic for H1 and H2: share of test crashes on the top 10% of road length under the signal rule, minus the share under the braking rule. Intervals: 95% spatial block bootstrap over 0.02 degree tiles, 2,000 draws, seed 2026.

| | Claim | Supported if |
|---|---|---|
| **H1 (primary)** | Signals beat braking weights | Interval above 0 for A and B, in Philadelphia and in Atlanta |
| **H2** | Signals beat the braking map | Same rule as H1 |
| **H3 (secondary)** | Braking weights add to a crash model that has traffic volume, length, road class, signals and junction size | Philadelphia: gain in test log-likelihood, interval above 0 for A and B; slopes from 2016 to 2019, intercept re-estimated |

H1 needs all four intervals above 0, so no correction for multiple tests is applied.

**What the abstract will say**

| Philadelphia | Atlanta | Sentence |
|---|---|---|
| Supported | Supported | Signals ranked roads better than braking weights in both cities |
| Supported | No clear difference | The advantage of signals was confirmed in Philadelphia but not in Atlanta |
| Supported | Reversed | Signals were better in Philadelphia, braking weights in Atlanta |
| Anything else | Any | Both city results as they are; H1 not supported |

"Reversed" means both intervals lie below 0. Every other mixed case is "no clear difference".

Whatever the result, the abstract also carries this sentence: "Braking data were sparse (100 drivers and 5,000 trips per city), and signal locations may partly reflect past crashes."

Test segments: 9,834 in Philadelphia (890 km, 43.4% with a signal within 20 m) and up to 79,735 in Atlanta (8,753 km, 17.0%).

**Reported without a pass mark:** shares at 5% and 20% of road length; AADT alone, junction size per km and short segments first; weights from the other city; H3 in Atlanta by spatial cross-validation. Memphis is not tested because no public file of all crashes with coordinates was found.

## 6. If a file is not as described

- Both crash files are read and checked before any result of either city is computed.
- A needed column is missing, or county names do not match: the script stops before any result. Only the reading of names may then be corrected; this is logged as a deviation.
- A year is missing: the test runs on the years present, and this is reported.
- ARC refuses use, or the Atlanta file is unusable, before any result is seen: the Atlanta part is taken out of the script, this is logged as a deviation, H1 is judged in Philadelphia only, and the claim is limited to Philadelphia.
- ARC answers after the test: its answer on coverage and repeated records is reported in the paper.
- The script stops with an error after a result has been shown: the partial report is kept, the fix is logged, and both reports are published.

## 7. Known limits

- **Signals are not independent of crashes.** Cities install signals partly where crashes happen. The signal rule needs no crash file, but it may carry past crash history. H1 is about screening value, not cause.
- Philadelphia 2023 to 2025 is a new period on the same streets, so some agreement with 2016 to 2019 is expected. Atlanta is the stronger test.
- Driving data are from 2017 to 2019; road features are from OpenStreetMap in December 2026. Signals were not checked against official lists.
- **Sparse braking data.** With 100 drivers and 5,000 trips per city, the results concern sparse probe data, not maps built from millions of vehicles.
- **Missing signals.** OpenStreetMap may lack some signals, and its coverage may differ between the cities. Missing signals weaken the signal rule directly, and also the braking weights, which use signals as one road feature.
- **Repeated records in Atlanta.** The public layer has no crash identifier. If some crashes appear more than once, the places where they occurred count too much. This could move the result in either direction. Identical rows are not removed, because the layer has no crash date and two real crashes at one junction can look the same.
- H1 was not tuned for Atlanta, and its power there is unknown.

These limits are reported in the same words whether H1 is supported, unclear or reversed. They are not used to explain away one outcome only.

## 8. Procedure

1. `confirm_test.py prepare` builds and hashes the frozen tables. `confirm_test.py rehearse` checks the code on Philadelphia 2016 to 2019, and the Atlanta file reader on invented crashes.
2. This plan, the scripts, the weights and freeze.json are uploaded to OSF and registered. Segment tables are identified by sha256 only, because derived trip data are not redistributed.
3. Only then are the crash files downloaded. Their sha256 values and file times are logged by the script.
4. `confirm_test.py run` runs once. All results are reported, whatever they show.
5. Hypotheses and pass marks do not change after registration. Any deviation is written with its date and reason in a deviation log, which is published with the paper.

| File | sha256 |
|---|---|
| confirm_test.py | 6936f3a605e2f1b531610c037c4ab1cc4e628939112c04535a82f868554b4fc1 |
| check178_weights.csv | 28a1e0308a25c7478f53fed533e00f5710ea9f3fe83a7e64d2f29f457eb704a8 |
| frozen_philadelphia.csv | 1e1a29a07253767d0a564926f52c40a5e16399ab7eab9d608077ac771f98af6c |
| frozen_atlanta.csv | 9954deafa443d8c633fe9c8f517470e6b3670dab07f32c7916cce59e3b2999bb |
| freeze.json (lists every other script) | 4c70a6104e1b1ddbd17343c433a4a11b9e57ad4f20fccd234b9900925740e515 |

Shared modules not listed in freeze.json are those of commit 29009b5 of https://github.com/hiwa-1101/harsh-braking-akm. The reports of the exploratory checks 177, 178, 180, 182 and 184 and the rehearsal report are attached.
