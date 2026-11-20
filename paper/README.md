# The Slope Lives in the Data — paper source

## Layout
- `main.tex`, `refs.bib`, `main.bbl`: paper source. arXiv does not run BibTeX, so `main.bbl` (real BibTeX output) is shipped with the source. Regenerate it after any change to citations.
- `arxiv_submission.tar.gz`: ready-to-upload bundle (tex + bbl + bib + figure PDFs)
- `figures/`: figures (PDF for the paper, PNG for preview)
- `code/theory_sim.py`: exact expected-loss computations for the decoupled quanta model
- `code/sparse_parity.py`: multitask sparse parity experiment (many MLPs trained in parallel on one GPU)
- `code/make_figures.py`: builds all figures and `results/summary.json`
- `code/make_bbl.py`: legacy fallback that writes `main.bbl` without BibTeX (superseded; use `bibtex`)
- `results/`: raw JSON outputs (`main.json`, `capped4000.json`, `capsweep_*.json`, `diag_*.json`, `theory.json`, `summary.json`)

## Reproduce (about 40 minutes on one 8 GB laptop GPU)
```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib torch
PY=.venv/bin/python
$PY code/theory_sim.py results/theory.json
COMMON="--n_bits 16 --alpha 0.5 --steps 30000 --eval_every 1000"
$PY code/sparse_parity.py --out results/main.json $COMMON --gamma_flat 0.1 --gamma_conc 1.0 --cap 1500 \
    --conditions natural,flat,concentrated,capped --Ds 2000,4000,8000,16000,32000,64000,128000 --seeds 2
$PY code/sparse_parity.py --out results/capped4000.json $COMMON --cap 4000 --conditions capped \
    --Ds 2000,4000,8000,16000,32000,64000,128000 --seeds 2
for c in 1000 1500 2000 2500 3000 4000 6000 8000; do
  $PY code/sparse_parity.py --out results/capsweep_$c.json $COMMON --cap $c --conditions capped --Ds 128000 --seeds 2
done
$PY code/make_figures.py .
```

## Compile / preview the PDF
- Easiest: upload `arxiv_submission.tar.gz` to Overleaf (New Project → Upload Project) and compile with pdfLaTeX.
- Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (or `latexmk -pdf main.tex`). Copy the resulting `main.bbl` next to `main.tex` before rebuilding `arxiv_submission.tar.gz`.
- `overleaf_The_Slope_Lives_in_the_Data.zip`: Overleaf bundle (no `.bbl`; Overleaf runs BibTeX itself).

## Before submitting to arXiv
1. Replace the placeholder email (`email@example.com`) in the `\author` line of `main.tex`; author and affiliation are already set.
2. Compile once (Overleaf or locally) and read the PDF end to end.
3. Upload `arxiv_submission.tar.gz`. Suggested primary category: cs.LG (cross-list: stat.ML, cs.CL).
4. arXiv policy: AI tools cannot be authors; AI assistance is disclosed in the Acknowledgments. First-time submitters to cs.LG may need an endorsement.
5. Consider releasing `code/` and `results/` publicly (e.g. GitHub) and adding the link to the paper.
