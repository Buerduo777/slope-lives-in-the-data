# Ancillary files: code and results for "The Slope Lives in the Data"

- `code/theory_sim.py`: exact expected loss (binomial counts) in the decoupled quanta model
- `code/sparse_parity.py`: multitask sparse parity; many MLPs trained in parallel on one GPU.
  Checkpoints are selected on a validation set; test error is reported at that checkpoint.
- `code/make_figures.py`: rebuilds the figures and `results/summary.json`
- `results/`: raw outputs used in the paper (`exp_v2.json`, `diag_v2_*.json`, `theory.json`, `summary.json`)
- `requirements.txt`: the exact package versions used (Python 3.14). torch is needed only for `sparse_parity.py`.

Reproduce (about 70 minutes on one 8 GB GPU), from this directory:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python
$PY code/theory_sim.py results/theory.json
$PY code/sparse_parity.py --out results/exp_v2.json --sweep_caps 1000,2000,2500,3000,6000,8000
DIAG="--conditions natural,capped1500 --Ds 32000,128000 --seeds 3"
$PY code/sparse_parity.py --out results/diag_v2_width2048.json $DIAG --width 2048
$PY code/sparse_parity.py --out results/diag_v2_steps120k.json $DIAG --steps 120000 --eval_every 4000
$PY code/sparse_parity.py --out results/diag_v2_wd3e-2.json $DIAG --wd 3e-2
$PY code/make_figures.py .
```

## Six pre-registered analyses of DataDecide (`datadecide/`)

"Pre-registered" means that each plan was committed to the project's git repository before the quantities it
defines were computed on real data, and was not edited afterwards. `datadecide/PROVENANCE.md` lists the commits
in order (plan, then code and calibration, then results). The times are the author's own commit times, not those
of a third-party registry.

- `PREREGISTRATION.md` to `PREREGISTRATION_6.md`: the six analysis plans (5 and 6 were planned together). The plans
  call a pair "significantly ordered" when its gap exceeds two standard errors over seeds; the paper calls this
  "separated", because with three seeds the threshold screens comparisons rather than testing them at a fixed level
- `analysis.py` to `analysis6.py`: the analyses. `revtest.py` holds the two tests introduced in analyses 5 and 6: the
  self-calibrating test of rank invariance (closest rank-invariant configuration and a parametric bootstrap) and the
  shared-shape test
- `selftest.py`, `selftest2.py`, `selftest5.py`, `selftest6.py`: calibrations on synthetic data with the real seed
  noise (`calibration5.json`, `calibration6.json`); analysis 3 has a built-in direction check;
  `calibration4_extra.py`: post hoc calibrations explaining why analysis 4 is not interpretable
- `exploratory.py`, `exploratory6.py`: analyses that were not pre-registered (floor sensitivity of analysis 1;
  exponent signature and floor/exponent decomposition after analysis 6, including how strongly seed noise couples
  the two estimates)
- `results.json` to `results6.json`, `exploratory_floor.json`, `exploratory6.json`, `calibration4_extra.json`: outputs
  used in Section 7 and Appendix B

Data and attribution. The DataDecide tables are not redistributed here; the commands below download them from
Hugging Face. They were released by Ai2 with DataDecide (Magnusson et al., 2025, "DataDecide: How to Predict Best
Pretraining Data with Small Experiments"); please cite that paper if you use them or the derived statistics in
`datadecide/*.json`. At the time of writing, the card of `allenai/DataDecide-eval-results` lists the ODC-BY license
and Ai2's Responsible Use Guidelines, and the card of `allenai/DataDecide-ppl-results` lists no license. The files used for the paper have SHA-256
`dda83054c20f9a378db63d48baf094b1d73ad5fa4b3af5e30768bff0ccd00886` (`ppl.parquet`) and
`b5012e963952ba2b5814bc07c260f8389c288db0ad7558e312db49fa1ab57fdf` (`macro_avg.parquet`); both matched the files
served by Hugging Face on 2026-11-21. Check with `sha256sum ppl.parquet macro_avg.parquet`.

The DataDecide part runs on a CPU in a few minutes. On 2026-11-21, a fresh environment built from `requirements.txt`
reproduced all eleven JSON outputs below bit for bit from these files; the sparse-parity runs need a GPU and were
not repeated in that check.

```bash
curl -L -o ppl.parquet https://huggingface.co/datasets/allenai/DataDecide-ppl-results/resolve/main/data/train-00000-of-00001.parquet
curl -L -o macro_avg.parquet https://huggingface.co/datasets/allenai/DataDecide-eval-results/resolve/main/data/macro_avg-00000-of-00001.parquet
$PY datadecide/selftest.py ppl.parquet 8
$PY datadecide/analysis.py ppl.parquet datadecide/results.json 2000
$PY datadecide/exploratory.py ppl.parquet datadecide/exploratory_floor.json 500
$PY datadecide/selftest2.py ppl.parquet 20
$PY datadecide/analysis2.py ppl.parquet datadecide/results2.json 2000
$PY datadecide/analysis3.py ppl.parquet datadecide/results3.json
$PY datadecide/analysis4.py macro_avg.parquet datadecide/results4.json 2000
$PY datadecide/calibration4_extra.py macro_avg.parquet ppl.parquet datadecide/calibration4_extra.json
$PY datadecide/selftest5.py ppl.parquet macro_avg.parquet datadecide/calibration5.json 100 500
$PY datadecide/analysis5.py ppl.parquet macro_avg.parquet datadecide/results5.json 2000
$PY datadecide/selftest6.py ppl.parquet datadecide/calibration6.json 100 500
$PY datadecide/analysis6.py ppl.parquet datadecide/results6.json 2000
$PY datadecide/exploratory6.py ppl.parquet datadecide/results6.json datadecide/exploratory6.json
$PY code/make_figures.py .
```
