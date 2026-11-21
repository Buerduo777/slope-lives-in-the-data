# Ancillary files: code and results for "The Slope Lives in the Data"

- `code/theory_sim.py`: exact expected loss (binomial counts) in the decoupled quanta model
- `code/theory_geometry.py`, `code/theory_multidomain.py`: exact checks of the geometry results (one curve, exchange
  rates, floors, temperature; several domains), with derivations in `theory/geometry.md` (Section 5.7, Appendix C)
- `code/sparse_parity.py`: multitask sparse parity; many MLPs trained in parallel on one GPU.
  Checkpoints are selected on a validation set; test error is reported at that checkpoint.
- `code/make_figures.py`: rebuilds the figures and `results/summary.json`
- `results/`: raw outputs used in the paper (`exp_v2.json`, `diag_v2_*.json`, `theory.json`, `theory_geometry.json`,
  `theory_multidomain.json`, `summary.json`)
- `requirements.txt`: the exact package versions used (Python 3.14). torch is needed only for `sparse_parity.py` and
  analysis 9, tokenizers only for analysis 9.

Reproduce (about 70 minutes on one 8 GB GPU), from this directory:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python
$PY code/theory_sim.py results/theory.json
$PY code/theory_geometry.py results/theory_geometry.json
$PY code/theory_multidomain.py results/theory_multidomain.json
$PY code/sparse_parity.py --out results/exp_v2.json --sweep_caps 1000,2000,2500,3000,6000,8000
DIAG="--conditions natural,capped1500 --Ds 32000,128000 --seeds 3"
$PY code/sparse_parity.py --out results/diag_v2_width2048.json $DIAG --width 2048
$PY code/sparse_parity.py --out results/diag_v2_steps120k.json $DIAG --steps 120000 --eval_every 4000
$PY code/sparse_parity.py --out results/diag_v2_wd3e-2.json $DIAG --wd 3e-2
$PY code/make_figures.py .
```

## Eight pre-registered analyses of DataDecide (`datadecide/`)

"Pre-registered" means that each plan was committed to the project's git repository before the quantities it
defines were computed on real data, and was not edited afterwards, except that the plan of analysis 7 received one
amendment (a same-size test), committed before anything it defines was computed on real data. `datadecide/PROVENANCE.md` lists the commits
in order (plan, then code and calibration, then results). The times are the author's own commit times, not those
of a third-party registry.

- `PREREGISTRATION.md` to `PREREGISTRATION_8.md`: the eight analysis plans (5 and 6 were planned together). The plans
  call a pair "significantly ordered" when its gap exceeds two standard errors over seeds; the paper calls this
  "separated", because with three seeds the threshold screens comparisons rather than testing them at a fixed level
- `analysis.py` to `analysis8.py`: the analyses. Analysis 7 asks whether all 11 evaluation sets order the models the
  same way; analysis 8 whether a few shared size profiles describe the effects, and whether reversals are rarer on
  narrow sets. `revtest.py` holds the two tests introduced in analyses 5 and 6: the
  self-calibrating test of rank invariance (closest rank-invariant configuration and a parametric bootstrap) and the
  shared-shape test
- `selftest.py`, `selftest2.py`, `selftest5.py`, `selftest6.py`: calibrations on synthetic data with the real seed
  noise (`calibration5.json`, `calibration6.json`), and `calibration7.py`, `calibration8.py` (`calibration7.json`,
  `calibration8.json`); analysis 3 has a built-in direction check;
  `calibration4_extra.py`: post hoc calibrations explaining why analysis 4 is not interpretable
- `exploratory.py`, `exploratory6.py`, `exploratory7.py`: analyses that were not pre-registered (floor sensitivity of
  analysis 1; exponent signature and floor/exponent decomposition after analysis 6, no longer interpreted in the
  paper; what each filter changes, set by set, after analysis 7)
- `results.json` to `results8.json`, `exploratory_floor.json`, `exploratory6.json`, `exploratory7.json`,
  `calibration4_extra.json`: outputs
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
reproduced the eleven JSON outputs of analyses 1-6 bit for bit from these files, and later the same day the five
outputs of analyses 7 and 8; the sparse-parity runs need a GPU and were not repeated in these checks.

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
$PY datadecide/calibration7.py ppl.parquet datadecide/calibration7.json 100
$PY datadecide/analysis7.py ppl.parquet datadecide/results7.json 1000
$PY datadecide/exploratory7.py ppl.parquet datadecide/exploratory7.json
$PY datadecide/calibration8.py ppl.parquet datadecide/calibration8.json 50
$PY datadecide/analysis8.py ppl.parquet datadecide/results8.json 200
$PY code/make_figures.py .
```

## Analysis 9: reweighting within one domain (`reweighting/`)

A controlled, pre-registered test of whether temperature reweighting of one domain's clusters changes its data
exponent (Section 8 and Appendix D). The plan was committed before any model was trained on the experiment's data;
`reweighting/PROVENANCE.md` lists the commits in order and the SHA-256 hashes of the four Wikipedia shards used.

- `PREREGISTRATION_9.md`: the plan (hypotheses, test, reading rules, calibration criterion, threats)
- `prepare.py`: tokenizer, held-out split and k-means clusters of English Wikipedia; `make_streams.py`: the nine
  training streams; `model.py`, `train.py`, `run_all.sh`: the 25M-parameter model and the nine runs
- `analysis9.py`: the pre-registered analysis; `calibration9.py`: its calibration on synthetic curves;
  `exploratory9.py`: diagnostics written after the results (not pre-registered)
- `runs/run_{natural,flat,conc}_s{0,1,2}.json`: the raw outputs of the nine runs; `results9.json`,
  `calibration9.json`, `exploratory9.json`: outputs used in Section 8 and Appendix D; `smoke/`: the disclosed smoke
  test and the data summaries

The Wikipedia text is not redistributed. Training takes about 35 minutes per run on one 8 GB GPU and is not bitwise
deterministic (`torch.compile`, bf16); the analysis scripts are deterministic given `runs/`.

```bash
for i in 00000 00001 00002 00003; do
  curl -L -o wiki/train-$i-of-00041.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-$i-of-00041.parquet
done
$PY reweighting/prepare.py wiki prep
$PY reweighting/make_streams.py prep streams                      # 2.9 GB
reweighting/run_all.sh prep streams reweighting/runs $PY          # about 5.3 hours
$PY reweighting/calibration9.py reweighting/calibration9.json
$PY reweighting/analysis9.py reweighting/runs reweighting/results9.json
$PY reweighting/exploratory9.py reweighting/runs prep reweighting/exploratory9.json
```
