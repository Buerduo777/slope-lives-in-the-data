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

## If you choose data with small models

**The usual playbook.** Train a small model on each candidate corpus or mixture, keep the one with the lowest loss,
and scale it up. This assumes that the recipe that wins small also wins big. That is true for one kind of data gain,
an intercept shift, and false for the other, a change of slope. One small run cannot tell you which one you have.

**What we found when we checked.**

1. **Small models agree with each other, not with the large one.** In DataDecide, models of 4M–20M parameters rank
   25 corpora almost identically: at most 0.7% of pairs swap between any two of these sizes. Yet about one in ten of
   the pairs they order is reversed at 1B. Agreement among proxies looks like confirmation; it is not.
2. **The mistake has a direction.** Recipes that concentrate the data win small and lose big. In our controlled
   experiment, the recipe a small-scale ablation would pick finished last. In DataDecide, all 33 reversals between
   quality filters of different strength have the stronger filter ahead at the smaller scale, though they come from
   only three filter pairs.
3. **Some winners are invisible at small scale.** Capping how often each skill appears was within 1.1% of the
   baseline at small sizes and ended with 38% lower error. A small ablation does not reject such a recipe, but gives
   no reason to pick it either.
4. **It is not just the hyperparameters.** Rankings also change within a single 1B training run, where the model
   and its settings are fixed: 22 reversals against 3 expected from noise.
5. **"Better" depends on what you measure.** The 11 evaluation sets disagree about which corpus is better, even
   among the quality filters of one corpus.

**Why it matters.** +0.01 in a scaling exponent is worth 1.3–1.4× compute. A slope gain that looks like nothing at
small scale overtakes a fixed 3× intercept gain near 3×10²² FLOPs.

**What to do instead** (Section 9 of the paper):

1. Fix the target first: an external evaluation set that is never filtered. Report its parts, not only the average.
2. Train each candidate at three or more scales, the largest you can afford, with at least two seeds at the top.
   If the largest run is the one you would have run anyway, the two smaller ones add about 21% of base training
   compute. Keep the smallest scale past the early-training transition.
3. Look for rank reversals between your largest scales, tested against seed noise. That is where they occur:
   reversals per e-fold of scale are about ten times more frequent above 150M than below 20M.
4. Do not fit loss floors or exponents on small models alone; small models do not pin down the floor.
5. Treat recipes tuned at small scale, especially aggressive filters, as provisional until a larger run confirms them.

## The framework

| | Result |
|---|---|
| **Criterion** | An intervention changes the exponent if and only if its exchange rate between raw and useful data varies with scale. Intercept effects never change rankings at any scale, so a rank reversal beyond noise is a signature of a scale-dependent effect that needs no fit and no loss floor. |
| **Price** | On both published Chinchilla fits, +0.01 in either exponent is worth **1.3–1.4× compute** between 10¹⁸ and 10²⁶ FLOPs. |
| **Ceiling** | In a quanta model with decoupled training and test distributions, no allocation of data can raise the data exponent above the skill-frequency exponent α, and the optimal Zipf-shaped training distribution never becomes more concentrated as the budget grows (mean-count approximation). |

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

## Collaborate: the large-scale test

This paper reaches as far as one laptop GPU and public runs allow. Its central open question needs more than that,
and I am looking for collaborators to settle it, with a joint paper as the goal.

**Open questions.**

1. **Does reweighting within one domain change the exponent?** The quanta model says yes; universality says no. Our
   test at 25M parameters could not tell them apart, and Section 8 of the paper spells out what a decisive test
   needs: clusters that sort skills by frequency (one run of natural sampling checks this), sizes that span at least
   a decade past the early-training transition, a model that capacity does not limit, and a few times more text than
   our Wikipedia pool. My rough estimate is a 125M-parameter model, about 2B tokens per run, and roughly 40 A100-hours.
2. **Do rankings of data recipes reverse beyond 1B?** In DataDecide, reversals become more frequent with scale, and
   1B is where the data ends. The protocol in Section 9 can be run on any family of recipes at three or more scales.
3. **Existing multi-scale runs.** If you have losses or evaluation scores of several data recipes at several scales,
   our tests can be run on them without training anything new.

**What I bring:** the theory, the pre-registered protocol, calibrated tests and analysis code, and the full pipeline
of the Wikipedia experiment.

**What would help:** compute, larger or more diverse corpora, or runs that already exist.

**How we would work:** the plan is written and committed before anything is computed, and the results are reported
whatever they turn out to be. Substantial contributions mean co-authorship.

To get in touch, open an issue in this repository or use the contact details on my GitHub profile.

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
data are not redistributed here and keep their own licenses; the public runs analysed here are from DataDecide
(Magnusson et al., 2025).

## AI usage statement

This repository and the paper were developed with the help of an AI assistant, Claude (Anthropic). It was used for
literature search, mathematical derivations, experiment and analysis code, documentation and drafting the paper. The
author set the research direction, made the research decisions, reviewed all content and takes full responsibility
for it. The results of our own analyses and experiments come from the code and raw outputs in this repository and
can be checked by rerunning them.
