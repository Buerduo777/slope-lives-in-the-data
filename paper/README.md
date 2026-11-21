# The Slope Lives in the Data — paper source

## Layout
- `main.tex`, `refs.bib`, `main.bbl`: paper source. arXiv does not run BibTeX, so `main.bbl` (real BibTeX output) is shipped with the source. Regenerate it after any change to citations.
- `arxiv_submission.tar.gz`: ready-to-upload bundle (tex + bbl + bib + figure PDFs, plus code and results as arXiv ancillary files under `anc/`)
- `arxiv_metadata.txt`: title, abstract (within arXiv's 1920-character limit) and suggested categories for the arXiv form
- `figures/`: figures (PDF for the paper, PNG for preview)
- `code/theory_sim.py`: exact expected-loss computations (binomial counts) for the decoupled quanta model
- `theory/geometry.md`: derivations for Section 5.7 (one curve, exchange rates, floors, temperature; several domains), with the outcome of analysis 8; exact checks in `code/theory_geometry.py` and `code/theory_multidomain.py` (`results/theory_geometry.json`, `results/theory_multidomain.json`)
- `code/sparse_parity.py`: multitask sparse parity experiment (many MLPs trained in parallel on one GPU). Checkpoints are selected on a validation set; test error is reported at the selected checkpoint, with final-checkpoint and test-selected errors recorded for comparison.
- `code/make_figures.py`: builds all figures and `results/summary.json`
- `code/make_bbl.py`: legacy fallback that writes `main.bbl` without BibTeX (superseded; use `bibtex`)
- `requirements.txt`: exact package versions used (Python 3.14; scipy >= 1.12 is required by the DataDecide tests)
- `anc_README.md`: the README shipped as `anc/README.md` in the arXiv bundle
- `make_bundles.sh`: rebuilds `arxiv_submission.tar.gz` and the Overleaf zip from tracked files
- `datadecide/`: eight pre-registered analyses of public DataDecide runs (Section 7 and Appendix B); analyses 1--3 are described here first. Each has a plan committed before its quantities were computed (`PREREGISTRATION.md`, `_2.md`, `_3.md`), the analysis (`analysis.py`, `analysis2.py`, `analysis3.py`), a calibration on synthetic losses (`selftest.py`, `selftest2.py`; analysis 3 has a built-in direction check) and outputs (`results.json`, `results2.json`, `results3.json`). `exploratory.py` (floor sensitivity of analysis 1) is not pre-registered. Analysis 4 (`PREREGISTRATION_4.md`, `analysis4.py`, `results4.json`) repeats analysis 2 on downstream accuracy and failed its own calibration; `calibration4_extra.py` (not pre-registered) shows why. Analyses 5 and 6 were planned together (`PREREGISTRATION_5.md`, `_6.md`) and share `revtest.py`: a self-calibrating test of rank invariance (closest rank-invariant configuration + parametric bootstrap; `analysis5.py`, calibration `selftest5.py` -> `calibration5.json`, output `results5.json`) and a shared-shape test plus within-run reversals (`analysis6.py`, `selftest6.py` -> `calibration6.json`, `results6.json`). `exploratory6.py` (not pre-registered) compares the departure from a shared shape with the exponent-difference signature and decomposes filter pairs into floor and exponent (no longer interpreted; see Appendix B). Analysis 7 (`PREREGISTRATION_7.md`, with one amendment committed before any real-data computation; `analysis7.py`, `calibration7.py` -> `calibration7.json`, `results7.json`) tests whether all 11 evaluation sets order the models the same way; `exploratory7.py` (not pre-registered) describes what each filter changes, set by set. Analysis 8 (`PREREGISTRATION_8.md`, `analysis8.py`, `calibration8.py` -> `calibration8.json`, `results8.json`) tests for a few shared size profiles (a CP decomposition) and for fewer reversals on narrow sets. `PROVENANCE.md` lists, in order, the commits of each plan, its code and calibration, and its results (the hashes are cited in Appendix B). The data files are not redistributed; see the commands below (SHA-256 of the files used: `ppl.parquet` dda83054c20f9a378db63d48baf094b1d73ad5fa4b3af5e30768bff0ccd00886, `macro_avg.parquet` b5012e963952ba2b5814bc07c260f8389c288db0ad7558e312db49fa1ab57fdf).
- `reweighting/`: analysis 9, a pre-registered controlled test of reweighting within one domain (English Wikipedia, 826 k-means clusters, temperatures 2/3, 1 and 2, a 25M-parameter model at 5M--160M tokens, three seeds; Section 8 and Appendix D). Plan `PREREGISTRATION_9.md`; data and model code `prepare.py`, `make_streams.py`, `model.py`, `train.py`, `run_all.sh`; analysis `analysis9.py` with calibration `calibration9.py` -> `calibration9.json`; outputs `runs/*.json` and `results9.json`; exploratory diagnostics `exploratory9.py` -> `exploratory9.json` (not pre-registered); the disclosed smoke test in `smoke/`; `PROVENANCE.md` lists the commits and the SHA-256 hashes of the Wikipedia shards. The run logs in `runs/*.log` are not shipped in the arXiv bundle, because they contain local paths.
- `results/`: raw JSON outputs (`exp_v2.json`: all 205 main and cap-sweep models; `diag_v2_*.json`: width, steps and weight-decay diagnostics; `theory.json`; `summary.json`). `results/archive_v1/` holds superseded first-round runs (test-set checkpoint selection).

## Reproduce (about 70 minutes on one 8 GB laptop GPU)
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python
$PY code/theory_sim.py results/theory.json                       # CPU, a few minutes
$PY code/theory_geometry.py results/theory_geometry.json         # CPU, about 2 minutes
$PY code/theory_multidomain.py results/theory_multidomain.json   # CPU, about 3 minutes
# main experiment: 5 conditions x 7 sizes x 5 seeds, plus the cap sweep at D=128k (205 models, ~50 min)
$PY code/sparse_parity.py --out results/exp_v2.json --sweep_caps 1000,2000,2500,3000,6000,8000
# diagnostics for the cap-1500 condition (3 seeds each)
DIAG="--conditions natural,capped1500 --Ds 32000,128000 --seeds 3"
$PY code/sparse_parity.py --out results/diag_v2_width2048.json $DIAG --width 2048
$PY code/sparse_parity.py --out results/diag_v2_steps120k.json $DIAG --steps 120000 --eval_every 4000
$PY code/sparse_parity.py --out results/diag_v2_wd3e-2.json $DIAG --wd 3e-2
$PY code/make_figures.py .
# DataDecide test of Prediction 6 (CPU, about 2 minutes; 2 MB of data from HuggingFace)
curl -L -o ppl.parquet https://huggingface.co/datasets/allenai/DataDecide-ppl-results/resolve/main/data/train-00000-of-00001.parquet
$PY datadecide/selftest.py ppl.parquet 8          # calibration on synthetic losses
$PY datadecide/analysis.py ppl.parquet datadecide/results.json 2000
$PY datadecide/exploratory.py ppl.parquet datadecide/exploratory_floor.json 500
$PY datadecide/selftest2.py ppl.parquet 20
$PY datadecide/analysis2.py ppl.parquet datadecide/results2.json 2000
$PY datadecide/analysis3.py ppl.parquet datadecide/results3.json
curl -L -o macro_avg.parquet https://huggingface.co/datasets/allenai/DataDecide-eval-results/resolve/main/data/macro_avg-00000-of-00001.parquet   # 139 MB
$PY datadecide/analysis4.py macro_avg.parquet datadecide/results4.json 2000
$PY datadecide/calibration4_extra.py macro_avg.parquet ppl.parquet datadecide/calibration4_extra.json
$PY datadecide/selftest5.py ppl.parquet macro_avg.parquet datadecide/calibration5.json 100 500
$PY datadecide/analysis5.py ppl.parquet macro_avg.parquet datadecide/results5.json 2000
$PY datadecide/selftest6.py ppl.parquet datadecide/calibration6.json 100 500
$PY datadecide/analysis6.py ppl.parquet datadecide/results6.json 2000
$PY datadecide/exploratory6.py ppl.parquet datadecide/results6.json datadecide/exploratory6.json
$PY datadecide/calibration7.py ppl.parquet datadecide/calibration7.json 100     # about 4 minutes on 20 cores
$PY datadecide/analysis7.py ppl.parquet datadecide/results7.json 1000
$PY datadecide/exploratory7.py ppl.parquet datadecide/exploratory7.json
$PY datadecide/calibration8.py ppl.parquet datadecide/calibration8.json 50      # about 3 minutes on 20 cores
$PY datadecide/analysis8.py ppl.parquet datadecide/results8.json 200            # about 10 minutes on 20 cores
$PY code/make_figures.py .                          # adds the DataDecide figure
```
On 2026-11-21 the DataDecide commands above, run from the unpacked arXiv bundle in a fresh environment built from `requirements.txt`, reproduced all eleven JSON outputs of analyses 1--6 bit for bit, and `make_figures.py` reproduced `results/summary.json`. Later the same day, the five outputs of analyses 7 and 8 (`calibration7.json`, `results7.json`, `exploratory7.json`, `calibration8.json`, `results8.json`), run in the same fresh environment from a copy of `datadecide/`, were reproduced bit for bit as well. The sparse-parity runs (GPU) and the exact theory computations were not repeated in these checks.

Analysis 9 (GPU, about 5.3 hours for the nine runs): see `reweighting/PROVENANCE.md` and the commands in `anc_README.md`.

## Compile / preview the PDF
- Easiest: upload `arxiv_submission.tar.gz` to Overleaf (New Project → Upload Project) and compile with pdfLaTeX.
- Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (or `latexmk -pdf main.tex`), then `./make_bundles.sh` to rebuild both bundles with the fresh `main.bbl`.
- `overleaf_The_Slope_Lives_in_the_Data.zip`: Overleaf bundle (no `.bbl`; Overleaf runs BibTeX itself).

## Before submitting to arXiv
1. Check the `\author` line of `main.tex` (name, affiliation, email).
2. Compile once (Overleaf or locally) and read the PDF end to end.
3. Upload `arxiv_submission.tar.gz`. Suggested primary category: cs.LG (cross-list: stat.ML, cs.CL).
4. arXiv policy: AI tools cannot be authors; AI assistance is disclosed in the Acknowledgments. First-time submitters to cs.LG may need an endorsement.
5. Consider making this repository public before submitting (e.g. on GitHub). Appendix B cites the commit hashes of the pre-registered plans, which readers can then check. Do not rewrite the git history afterwards, or the hashes will no longer match.
