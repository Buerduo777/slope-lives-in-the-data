# The Slope Lives in the Data — paper source

## Layout
- `main.tex`, `refs.bib`, `main.bbl`: paper source. arXiv does not run BibTeX, so `main.bbl` (real BibTeX output) is shipped with the source. Regenerate it after any change to citations.
- `arxiv_submission.tar.gz`: ready-to-upload bundle (tex + bbl + bib + figure PDFs, plus code and results as arXiv ancillary files under `anc/`)
- `arxiv_metadata.txt`: title, abstract (within arXiv's 1920-character limit) and suggested categories for the arXiv form
- `figures/`: figures (PDF for the paper, PNG for preview)
- `code/theory_sim.py`: exact expected-loss computations (binomial counts) for the decoupled quanta model
- `code/sparse_parity.py`: multitask sparse parity experiment (many MLPs trained in parallel on one GPU). Checkpoints are selected on a validation set; test error is reported at the selected checkpoint, with final-checkpoint and test-selected errors recorded for comparison.
- `code/make_figures.py`: builds all figures and `results/summary.json`
- `code/make_bbl.py`: legacy fallback that writes `main.bbl` without BibTeX (superseded; use `bibtex`)
- `datadecide/`: six pre-registered analyses of public DataDecide runs (Section 7 and Appendix B); analyses 1--3 are described here first. Each has a plan committed before its quantities were computed (`PREREGISTRATION.md`, `_2.md`, `_3.md`), the analysis (`analysis.py`, `analysis2.py`, `analysis3.py`), a calibration on synthetic losses (`selftest.py`, `selftest2.py`; analysis 3 has a built-in direction check) and outputs (`results.json`, `results2.json`, `results3.json`). `exploratory.py` (floor sensitivity of analysis 1) is not pre-registered. Analysis 4 (`PREREGISTRATION_4.md`, `analysis4.py`, `results4.json`) repeats analysis 2 on downstream accuracy and failed its own calibration; `calibration4_extra.py` (not pre-registered) shows why. Analyses 5 and 6 were planned together (`PREREGISTRATION_5.md`, `_6.md`) and share `revtest.py`: a self-calibrating test of rank invariance (closest rank-invariant configuration + parametric bootstrap; `analysis5.py`, calibration `selftest5.py` -> `calibration5.json`, output `results5.json`) and a shared-shape test plus within-run reversals (`analysis6.py`, `selftest6.py` -> `calibration6.json`, `results6.json`). `exploratory6.py` (not pre-registered) compares the departure from a shared shape with the exponent-difference signature and decomposes filter pairs into floor and exponent. The data files are not redistributed; see the commands below.
- `results/`: raw JSON outputs (`exp_v2.json`: all 205 main and cap-sweep models; `diag_v2_*.json`: width, steps and weight-decay diagnostics; `theory.json`; `summary.json`). `results/archive_v1/` holds superseded first-round runs (test-set checkpoint selection).

## Reproduce (about 70 minutes on one 8 GB laptop GPU)
```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib torch pandas pyarrow
PY=.venv/bin/python
$PY code/theory_sim.py results/theory.json                       # CPU, a few minutes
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
$PY code/make_figures.py .                          # adds the DataDecide figure
```

## Compile / preview the PDF
- Easiest: upload `arxiv_submission.tar.gz` to Overleaf (New Project → Upload Project) and compile with pdfLaTeX.
- Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (or `latexmk -pdf main.tex`). Copy the resulting `main.bbl` next to `main.tex` before rebuilding `arxiv_submission.tar.gz`.
- `overleaf_The_Slope_Lives_in_the_Data.zip`: Overleaf bundle (no `.bbl`; Overleaf runs BibTeX itself).

## Before submitting to arXiv
1. Check the `\author` line of `main.tex` (name, affiliation, email).
2. Compile once (Overleaf or locally) and read the PDF end to end.
3. Upload `arxiv_submission.tar.gz`. Suggested primary category: cs.LG (cross-list: stat.ML, cs.CL).
4. arXiv policy: AI tools cannot be authors; AI assistance is disclosed in the Acknowledgments. First-time submitters to cs.LG may need an endorsement.
5. Consider releasing `code/` and `results/` publicly (e.g. GitHub) and adding the link to the paper.
