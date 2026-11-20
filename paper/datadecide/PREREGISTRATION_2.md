# Pre-registered analysis 2: do true rank reversals grow with the log scale gap?

Written on 2026-11-21, before computing any of the quantities defined below.

**What we had already seen.** The schema of `allenai/DataDecide-ppl-results` and the results
of analysis 1 (`PREREGISTRATION.md`):
- final losses per recipe and size;
- the 150M→1B reversals with no significance filter at 150M (15 pairs);
- the loss floor diagnostics.

**What we had not computed.** Reversals that are significant at *both* scales, for any pair of
scales; their rate as a function of the scale gap; and anything else defined in this file.

This file is committed before those quantities are computed.

## Idea

Suppose recipes differ only in intercept, so that L_r(N) = E + c_r·g(N) with a common shape g.
Then their ranking is the same at every scale, and only noise can reorder them. A ranking that
changes beyond noise at both scales (a *true reversal*) requires a scale-dependent difference:
a different exponent, a different floor, or a different curve shape.

Under power laws with a shared floor and different exponents, a pair reverses between N_a and
N_b = N_a·e^ℓ if and only if δ·ℓ > ρ. Here δ is the exponent difference (trailing minus
leading) and ρ is the log-ratio of the two reducible losses at N_a. The true-reversal rate
should therefore grow with ℓ = ln(N_b/N_a). DataDecide reports that decision accuracy rises
roughly log-linearly with proxy compute, but that measure mixes noise with true reversals.
This analysis separates them, and it needs no loss floor and no curve fit.

## Data and quantities

- Same file, loss, final-checkpoint rule and complete-run rule as analysis 1.
- Target: the mean log-perplexity over the 11 validation sets.
- **Sizes.** The 12 sizes with three complete seeds: 4M, 6M, 8M, 10M, 14M, 16M, 20M, 60M,
  90M, 150M, 300M and 1B.
- **Per recipe and size.** M = the mean over the 3 seeds, and S = their standard deviation.
- **Ordering of a pair at size N.** A recipe pair (i, j) is *significantly ordered* at N if
  |M_i − M_j| > 2·SE, where SE = sqrt(S_i²/3 + S_j²/3).
- **Reversal rate for a pair of sizes.** For N_a < N_b, let n_ab be the number of recipe pairs
  that are significantly ordered at both sizes, and v_ab the number among them whose order
  differs. Then r_ab = v_ab / n_ab and ℓ_ab = ln(N_b/N_a). There are 66 pairs of sizes.

## H1 (primary): true reversals grow with the scale gap

- **Statistic.** The slope b of a weighted least-squares fit r_ab = a + b·ℓ_ab over the 66
  pairs of sizes, with weights n_ab.
- **Uncertainty.** 2,000 bootstrap resamples of the 25 recipes, drawn with replacement.
  Pairs of copies of the same recipe are excluded, and everything is recomputed in each
  resample. We report the 95% percentile interval.
- **Decision.**
  - *Supported*: b > 0 and the interval excludes 0.
  - *Contradicted*: b < 0 and the interval excludes 0.
  - *Inconclusive*: otherwise.

  The total number of true reversals is reported as well.

## H2 (secondary, pre-registered): forecasting from small scales

This is the out-of-sample test.
- **Fit.** Fit r = a + b·ℓ by weighted least squares on the 45 pairs of sizes with
  N_b ≤ 150M.
- **Forecast.** Predict the pooled true-reversal rate over the 11 pairs of sizes with
  N_b = 1B, that is Σ n_ab·(a + b·ℓ_ab) / Σ n_ab.
- **Observed.** The pooled observed rate over the same pairs, Σ v_ab / Σ n_ab.
- **Decision.** Bootstrap over recipes as in H1, computing the difference observed − predicted
  in each resample.
  - *Forecast consistent*: the 95% interval of the difference contains 0.
  - *Forecast fails*: it does not.

  Predicted and observed rates are also reported for each of the 11 pairs.

## Secondary analyses (reported regardless)

- **S1.** H1 on each of the 11 validation sets separately (500 resamples).
- **S2.** H1 restricted to the 11 pairs of sizes with N_b = 1B, i.e. a fixed target with the
  decision scale varied.
- **S3.** The share of true reversals among all recipe pairs that are significantly ordered at
  N_a, so that ties at N_b are not dropped.

## Calibration before the real run

The method is checked on synthetic losses that keep the real per-size seed standard
deviations:
- *null*: intercept-only differences, so rankings are invariant with scale;
- *alternative*: exponents that differ across recipes.

The null should give b near 0, with H1 rarely *supported*.

## Known threats

- **Not only exponents.** Floor differences and curve-shape differences (for example
  hyperparameters that are not optimal at some sizes, as discussed by Wang et al., ICLR 2026)
  also produce true reversals. A positive result therefore shows that the data effects are
  not intercept-only, not specifically that exponents differ.
- **Few seeds.** Three seeds give noisy standard errors, so some reversals that pass the
  2·SE rule at both ends may still be noise. The calibration estimates how often this happens.
- **Dependent points.** The 66 pairs of sizes overlap, and the bootstrap over recipes does not
  remove that dependence.
