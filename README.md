# The Slope Lives in the Data

**How the training distribution, not data cleanliness, sets the exponent of neural scaling laws.**
Paper, code, raw results and pre-registered analysis plans.

[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg)](#citation)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey.svg)](LICENSE-PAPER.md)
![Python 3.14](https://img.shields.io/badge/python-3.14-3776ab.svg)

English | [中文](README.zh-CN.md) · [Paper (PDF)](paper/The_Slope_Lives_in_the_Data.pdf)

Data recipes for large models are chosen by comparing small ones, and scaling laws are fitted with the data held
fixed. Both practices hide the slope. A data intervention either shifts a scaling law's intercept, a constant-factor
gain that never changes how recipes rank, or changes its slope, a gain that compounds with scale and can reverse the
ranking. A comparison at one small scale cannot tell the two apart.

<p align="center">
  <img src="paper/figures/fig_rankflip.png" width="720" alt="Test error of three training distributions relative to natural sampling, across training-set sizes: the concentrated curriculum is best at the smallest size and worst at the largest, and capping ends with 38% lower error.">
</p>

*The ranking of data recipes flips with scale (multitask sparse parity, five seeds). The recipe that looks best at the
smallest training set finishes last; capping, indistinguishable from the baseline at first, ends with 38% lower error.
A single-scale comparison sees one column of this plot.*

**Who this is for:** anyone who picks pretraining data or mixtures with small proxy models, or fits scaling laws on a
fixed corpus.

## Main results

| | Result |
|---|---|
| **Criterion** | An intervention changes the exponent if and only if its exchange rate between raw and useful data varies with scale. Intercept effects never change rankings at any scale, so a rank reversal beyond noise is a signature of a scale-dependent effect that needs no fit and no loss floor. |
| **Price** | On both published Chinchilla fits, +0.01 in either exponent is worth **1.3–1.4× compute** between 10¹⁸ and 10²⁶ FLOPs. |
| **Ceiling** | In a quanta model with decoupled training and test distributions, no allocation of data can raise the data exponent above the skill-frequency exponent α, and the optimal Zipf-shaped training distribution never becomes more concentrated as the budget grows (mean-count approximation). |
| **Public runs** | In DataDecide (25 corpora, 4M–1B parameters, 3 seeds), models of 4M–20M rank the corpora almost identically, yet **9.8–11.5%** of the pairs they order are reversed at 1B. Downstream accuracy reverses too (**60** reversals at 90M–1B, 9 expected from noise), and so do rankings **within a single 1B run** at fixed model and hyperparameters (**22** against 3). |
| **Target** | The 11 evaluation sets do not order the models the same way, even among the quality filters of one corpus: filters change *what* is learned, not only how fast. At the aggregate level, the slope lives in the match between data and target. |

## What this does and does not show

- The evidence on real language models is **observational**: one public suite of runs up to 1B parameters. The
  controlled evidence that recipes change exponents comes from a synthetic task (sparse parity).
- Whether reweighting **within one domain** changes its exponent, as the quanta model predicts and universality denies,
  is **open**. Our controlled test on Wikipedia (a 25M-parameter transformer, 5M–160M tokens, 9 runs) was
  inconclusive: most of its range lies in an early-training transition, and its topic clusters do not sort skills by
  frequency (Section 8 of the paper).
- Two pre-registered analyses failed as tests, and two predictions of the several-domain model failed. The paper
  reports them alongside the successes.

## Repository

| Path | Contents |
|---|---|
| [`paper/`](paper/) | LaTeX source, bibliography, figures and the compiled PDF; [`paper/README.md`](paper/README.md) describes every file |
| [`paper/code/`](paper/code/) | exact computations for the quanta model, the sparse-parity experiment, figure scripts |
| [`paper/theory/`](paper/theory/) | derivations for the several-domain model |
| [`paper/results/`](paper/results/) | raw outputs of the theory checks and of all 205 sparse-parity models |
| [`paper/datadecide/`](paper/datadecide/) | analyses 1–8 of the public DataDecide runs: plans, calibrations, code, results |
| [`paper/reweighting/`](paper/reweighting/) | analysis 9, reweighting within Wikipedia: plan, data pipeline, training code, run outputs |
| [`data/`](data/) | checksums of every input file; the data itself is downloaded, not redistributed |
| [`notes/zh/`](notes/zh/) | the author's working notes in Chinese (superseded by the paper) |
| [`COMMIT_MAP.md`](COMMIT_MAP.md) | maps the commit hashes cited in the paper to this repository |

## Reproduce

```bash
cd paper
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

| Part | Hardware | Time | Instructions |
|---|---|---|---|
| Theory checks | CPU | about 10 min | [`paper/README.md`](paper/README.md#reproduce-about-70-minutes-on-one-8-gb-laptop-gpu) |
| Sparse-parity experiment (205 models) and figures | one 8 GB GPU | about 70 min | same section |
| DataDecide analyses 1–8 | CPU | up to about 10 min each | same section, or [`paper/anc_README.md`](paper/anc_README.md) |
| Wikipedia reweighting, analysis 9 | one 8 GB GPU | about 5.5 h (9 runs) | [`paper/reweighting/PROVENANCE.md`](paper/reweighting/PROVENANCE.md#reproduction) |

Input files are checked against SHA-256 hashes ([`data/SHA256SUMS`](data/SHA256SUMS)). The analysis scripts are
deterministic given the raw outputs: all outputs of analyses 1–8 were reproduced bit for bit in a fresh environment.
GPU training is not bitwise deterministic, so re-trained losses differ in the last digits.

## Pre-registration and provenance

Each of the nine analyses on real data has a written plan that was committed before any of its quantities were
computed on the real data; all but one also check their test on synthetic data. Raw outputs and results were committed
after the plan, and exploratory analyses are labelled as such. [`paper/datadecide/PROVENANCE.md`](paper/datadecide/PROVENANCE.md) and
[`paper/reweighting/PROVENANCE.md`](paper/reweighting/PROVENANCE.md) list the commits in order. The dates are git
commit dates and are not certified by a third party.

The paper cites commit hashes from the author's original repository. This repository holds the same history with the
author's e-mail address replaced, which changes every commit hash but no file; [`COMMIT_MAP.md`](COMMIT_MAP.md) maps
each original hash to its public counterpart and shows that the trees and dates are identical.

## Citation

```bibtex
@misc{hu2026slope,
  title  = {The Slope Lives in the Data: How the Training Distribution, Not Data Cleanliness,
            Sets the Exponent of Neural Scaling Laws},
  author = {Hu, Ziyin},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code: [MIT](LICENSE). Paper text, figures and results: [CC BY 4.0](LICENSE-PAPER.md). The DataDecide and Wikipedia
data are not redistributed here and keep their own licenses.

## Acknowledgments

The author used Claude (Anthropic), an AI assistant, for literature search, derivations, experiment code and
drafting, and reviewed all content. The public runs analysed here are from DataDecide (Magnusson et al., 2025).
