# Provenance of the DataDecide analyses

"Pre-registered" in the paper means: each analysis plan was committed to this project's git repository before the
quantities it defines were computed on real data, and was never edited afterwards. The times below are the author's
own git commit times (UTC+8). They are not certified by a third party; if the repository is made public, the hashes
let anyone check that the plans, code and results shown here are the committed versions.

| Analysis | Plan committed | Code (and calibration) committed | Results committed |
|---|---|---|---|
| 1 Exponents below the decision scale | `0c824c4` 01:15 | `b18529b` 01:28 | `0e2f57f` 01:37 |
| 2 True reversals and the scale gap | `bcaaaa5` 02:10 | `16e6e09` 02:11 | `efbc2fb` 02:14 |
| 3 Direction of filter reversals | `b5a0e73` 02:14 | `4db2641` 02:15 | `1e00425` 02:17 |
| 4 Downstream accuracy | `37d3bb1` 02:27 | `eeb982a` 02:28 | `6ed8634` 02:30 (calibration failed) |
| 5 and 6 Rank invariance; shared shape and within-run | `c0f49f3` 11:48 | `64eff1a` 11:51, calibrations `b837d4a` 11:51 | `b099398` 11:52 (5), `0bdbbe3` 11:54 (6) |
| 7 Do all evaluation sets order the models the same way? | `7d8140c` 18:31; amendment 1 `174fa36` 18:46 | `c398cd1` 18:51 (code and calibration) | `858c334` 18:55 |
| 8 How many directions, each with its own size profile? | `83c41b4` 19:30 | `e36f0b1` 19:35 (code and calibration) | `c892c01` 19:40 |

All times are on 2026-11-21. Each plan commit contains only the plan file(s): `git show --stat <hash>`.
Each plan file has exactly one commit, except `PREREGISTRATION_7.md`, which has two: the plan and amendment 1, which
added a same-size test. Both were committed before anything they define was computed on real data:
`git log -- paper/datadecide/PREREGISTRATION*.md`.

Not pre-registered: `exploratory.py` (floor sensitivity; added with the analysis 1 results, `0e2f57f`),
`calibration4_extra.py` (why analysis 4 failed; added with its results, `6ed8634`) and `exploratory6.py` (after
analysis 6; `c942aa4` 11:59, later extended with the floor/exponent noise correlation without changing its other
outputs), and `exploratory7.py` (after analysis 7: what the filters change, set by set).

## Every commit that touched `paper/datadecide/`, in order

| Commit | Time | Message |
|---|---|---|
| `0c824c4` | 2026-11-21 01:15 | Pre-register the DataDecide test of Prediction 6 (before any analysis) |
| `b18529b` | 2026-11-21 01:28 | Add DataDecide analysis code and its calibration check (before running on real data) |
| `0e2f57f` | 2026-11-21 01:37 | Run the pre-registered DataDecide test of Prediction 6 and report it |
| `bcaaaa5` | 2026-11-21 02:10 | Pre-register analysis 2: do true rank reversals grow with the log scale gap? (before computing it) |
| `16e6e09` | 2026-11-21 02:11 | Add analysis 2 code and calibration (before running on real data) |
| `efbc2fb` | 2026-11-21 02:14 | Analysis 2 results: true reversals grow with the scale gap (H1 supported); small-scale forecast fails (H2) |
| `b5a0e73` | 2026-11-21 02:14 | Pre-register analysis 3: does stronger filtering win early and lose late? (before computing it) |
| `4db2641` | 2026-11-21 02:15 | Add analysis 3 code with a direction unit check (before running on real data) |
| `1e00425` | 2026-11-21 02:17 | Analysis 3 results: within-family reversals all go the predicted way (33/0), but too few pairs to conclude |
| `37d3bb1` | 2026-11-21 02:27 | Pre-register analysis 4: replication of analysis 2 on downstream accuracy (before computing it) |
| `eeb982a` | 2026-11-21 02:28 | Add analysis 4 code (calibration runs first; before running on real data) |
| `6ed8634` | 2026-11-21 02:30 | Analysis 4 (downstream replication) is not interpretable: its calibration failed |
| `c0f49f3` | 2026-11-21 11:48 | Pre-register analyses 5 and 6 (before computing them on real data) |
| `64eff1a` | 2026-11-21 11:51 | Add code for analyses 5 and 6 and their calibrations (before running on real data) |
| `b837d4a` | 2026-11-21 11:51 | Calibrations of analyses 5 and 6 pass (run before the real analyses) |
| `b099398` | 2026-11-21 11:52 | Analysis 5 results: downstream accuracy rankings change beyond noise (H5 supported) |
| `0bdbbe3` | 2026-11-21 11:54 | Analysis 6 results: recipes do not share one curve shape; rankings change within a single 1B run |
| `c942aa4` | 2026-11-21 11:59 | Exploratory: the departure from a shared shape is exponent-shaped; stronger filters steeper with higher floors |
| `719a928` | 2026-11-21 14:03 | Exploratory 6: measure how seed noise couples the floor and exponent estimates |
| `ae8dbf4` | 2026-11-21 14:03 | Record the provenance of the pre-registered plans; pin the environment; track the anc README |
| `7d8140c` | 2026-11-21 18:31 | Pre-register analysis 7: do all evaluation sets order the models the same way? |
| `174fa36` | 2026-11-21 18:46 | Analysis 7, amendment 1: add a same-size test before touching real data |
| `c398cd1` | 2026-11-21 18:51 | Analysis 7: code and calibration (calibrated; run before the real analysis) |
| `858c334` | 2026-11-21 18:55 | Analysis 7 results: quality filters change what is learned, not only how fast |
| `f7d1ddd` | 2026-11-21 18:55 | Exploratory 7: what the filters change, set by set; provenance for analysis 7 |
| `cabc6c2` | 2026-11-21 18:56 | Provenance: correct a count in the message of f7d1ddd |
| `83c41b4` | 2026-11-21 19:30 | Pre-register analysis 8: how many directions, each with its own size profile? |
| `e36f0b1` | 2026-11-21 19:35 | Analysis 8: code and calibration (calibrated; run before the real analysis) |
| `c892c01` | 2026-11-21 19:40 | Analysis 8 results: data effects are many-dimensional; both predictions fail |

## Corrections to commit messages

Commit messages cannot be changed without rewriting the history that the hashes above refer to, so corrections are
recorded here.

- `f7d1ddd` says that 11 of the 14 variants are better than their parent on some sets and worse on others, beyond
  2 SE. `exploratory7.json` gives 10 of 14: 3 of 6 in F_DCLM, 4 of 4 in F_Falcon and 3 of 4 in F_Dolma, so 7 of the 10
  quality-filter variants. The same message says that a quality filter changes what is learned "about as much as
  removing all code". The spreads across sets are 0.066–0.121 nats, against 0.132 for removing code, so "up to about
  as much" is accurate.

## Changes to code after the results

- 2026-11-22: `selftest.py` (the calibration of analysis 1) wrote its synthetic files to a hard-coded temporary
  directory that exists only on the author's machine, so it failed elsewhere. It now writes them to a fresh temporary
  directory. Run with `ppl.parquet 8` before and after the change, its printed output is identical.
