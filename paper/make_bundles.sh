#!/usr/bin/env bash
# Rebuild arxiv_submission.tar.gz (source + main.bbl + ancillary files under anc/) and the Overleaf zip
# from tracked files. Run from anywhere after compiling, so that main.bbl matches refs.bib.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
a="$tmp/arxiv"
o="$tmp/overleaf"
mkdir -p "$a/figures" "$a/anc/code" "$a/anc/results" "$a/anc/datadecide" "$a/anc/theory" "$a/anc/reweighting/runs" "$a/anc/reweighting/smoke" "$o/figures"
cp main.tex main.bbl refs.bib "$a/"
cp figures/fig_*.pdf "$a/figures/"
cp anc_README.md "$a/anc/README.md"
cp requirements.txt "$a/anc/"
cp code/theory_sim.py code/theory_geometry.py code/theory_multidomain.py code/sparse_parity.py code/make_figures.py "$a/anc/code/"
cp results/exp_v2.json results/diag_v2_*.json results/theory.json results/theory_geometry.json results/theory_multidomain.json results/summary.json "$a/anc/results/"
cp theory/geometry.md "$a/anc/theory/"
cp datadecide/PREREGISTRATION*.md datadecide/PROVENANCE.md datadecide/*.py datadecide/*.json "$a/anc/datadecide/"
# analysis 9: plan, provenance, code, outputs; the run logs stay out (they hold local paths)
cp reweighting/PREREGISTRATION_9.md reweighting/PROVENANCE.md reweighting/*.py reweighting/run_all.sh reweighting/*.json "$a/anc/reweighting/"
cp reweighting/runs/*.json "$a/anc/reweighting/runs/"
cp reweighting/smoke/*.json "$a/anc/reweighting/smoke/"
cp main.tex refs.bib "$o/"
cp figures/fig_*.pdf "$o/figures/"
rm -f arxiv_submission.tar.gz overleaf_The_Slope_Lives_in_the_Data.zip
(cd "$a" && tar czf "$here/arxiv_submission.tar.gz" --owner=0 --group=0 --sort=name *)
(cd "$o" && zip -qr "$here/overleaf_The_Slope_Lives_in_the_Data.zip" .)
echo "wrote arxiv_submission.tar.gz ($(tar tzf arxiv_submission.tar.gz | grep -vc '/$') files) and overleaf_The_Slope_Lives_in_the_Data.zip"
