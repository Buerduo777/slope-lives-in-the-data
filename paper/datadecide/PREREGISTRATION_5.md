# Pre-registered analysis 5: a self-calibrating test of rank invariance

Written on 2026-11-21, together with analysis 6, and committed before computing on real data anything defined here.

**What we had already seen.**
- The results of analyses 1–4. In particular, analysis 4 computed on OLMES macro accuracy the number of true reversals
  over the 12 sizes (788) and the reversal rates from each of 4M–20M to 1B. Its calibration failed (18/20 false
  positives), so none of it was interpreted.
- After analysis 4 we found that, in the evaluation table, every run at 530M ends at step 51,250 of 57,786 (89%) and
  every run at 750M at step 26,250 of 63,589 (41%), for all three seeds. Analysis 4's 14-size variant therefore mixed in
  partly trained models. Here we use only the 12 sizes of analysis 2 (4M–300M and 1B).
- For design only, we computed the per-size spread and seed noise of the downstream metrics (table below) and ran the
  test on synthetic data. We computed no reversal statistic of these metrics restricted to the sizes used below.

**Why a new test.** Analysis 4 counted reversals that are significant at 2 SE with three seeds. Where recipes are
nearly tied (accuracy near chance), noise alone produces such reversals, and more of them for wider scale gaps, so its
calibration failed. Here the null distribution is computed for each data set from the closest configuration in which
rankings never change. The test is then valid whatever the signal-to-noise profile across sizes.

## Test (code: `revtest.py`, `rank_invariance_test`)

- **Null hypothesis.** One ordering of the recipes holds at every size; ties are allowed.
- **Statistic T.** The number of true reversals, as in analysis 2: pairs of recipes and pairs of sizes at which the
  difference is significant (|gap| > 2 SE over seeds) at both sizes, with opposite signs.
- **Null distribution.** A parametric bootstrap from the closest rank-invariant configuration:
  1. an order of the recipes, found by local search (moving one recipe at a time to any position), starting from the
     order of the mean standardized metric and minimizing Σ_k w_k Σ_r (M_rk − F_rk)², where w_k is 1 / the pooled
     squared standard error at size k;
  2. F, the isotonic regression of the recipe means onto that order at each size;
  3. three seeds per recipe and size simulated around F with the real per-recipe, per-size seed standard deviations,
     and T recomputed. B = 2,000 replicates; p = (1 + #{T* ≥ T}) / (1 + B).
- **Decision.** Rankings change beyond noise if p < 0.05. Otherwise the result is *inconclusive*: the test cannot
  establish invariance.

Projection creates ties wherever the data disagree with the order, which is the least favourable case for a count of
reversals, so the test is conservative near the null.

## Data

- **Downstream.** DataDecide evaluation table, task `olmes_10_macro_avg`. As in analysis 4:
  - the final value of a run is the mean over checkpoints with step ≥ 0.9 × its final step;
  - a run is complete if its final step is ≥ 95% of the default seed's final step;
  - the 12 sizes have three complete seeds each.
- **Informative regime.** The contiguous range of sizes, ending at 1B, at which SNR ≥ 3. Here SNR_k is the standard
  deviation over recipes of the mean metric divided by the root-mean-square standard error of a recipe mean.

  | size | SNR, `primary_metric` (accuracy) | SNR, `correct_prob_per_char` |
  |---|---|---|
  | 4M | 1.12 | 4.14 |
  | 6M | 1.48 | 2.93 |
  | 8M | 1.12 | 2.47 |
  | 10M | 0.82 | 2.40 |
  | 14M | 1.05 | 1.78 |
  | 16M | 1.65 | 2.16 |
  | 20M | 1.74 | 2.75 |
  | 60M | 2.51 | 4.42 |
  | 90M | 4.75 | 6.05 |
  | 150M | 5.75 | 7.44 |
  | 300M | 6.39 | 7.00 |
  | 1B | 6.91 | 6.47 |

  The rule gives 90M, 150M, 300M and 1B for accuracy, and 60M–1B for `correct_prob_per_char`.
- **Perplexity.** As in analysis 2: mean log-perplexity over the 11 sets, 12 sizes.

## H5 (primary)

On accuracy (`primary_metric`) over its informative regime (90M, 150M, 300M, 1B), rankings change beyond noise
(p < 0.05).

**Power (design stage, synthetic).** Synthetic recipes have the real spread (net of noise) and seed noise at each size;
crossings come from recipe-specific linear trends in ln N. Power of the test:

| recipe pairs whose sign changes between 90M and 1B | three seeds | ten seeds |
|---|---|---|
| 7.5% | 0.00 | 0.60 |
| 15% | 0.47 | 1.00 |
| 22% | 0.88 | 1.00 |

So an inconclusive result means that reversals, if present, are not frequent enough for three seeds to resolve. For
comparison, 6.7% of the perplexity comparisons that were significant at both 90M and 1B were reversed (analysis 2).

## Secondary analyses (reported regardless)

- **S1.** `correct_prob_per_char` over its informative regime (60M–1B).
- **S2.** Accuracy over all 12 sizes. This is not confirmatory, because analysis 4 reported its T.
- **S3.** Perplexity over the 12 sizes, and each of the 11 sets. This is not confirmatory, because analysis 2 reported
  T. It checks that analysis 2's conclusion survives a null that is not tied to the intercept-only family used in its
  calibration.
- **S4.** For perplexity only, the slope statistic of analysis 2 under the same null. In the design stage this
  statistic was not calibrated for accuracy over 12 sizes (27% false positives), so it is not used for accuracy.

## Calibration (run and reported before the real analysis)

For each null below we make 100 synthetic data sets with the real seed noise and run the test with B = 500:
- (a) analysis 4's accuracy null on the 12 sizes;
- (b) analysis 2's perplexity null;
- (c) a null with five groups of five tied recipes, on the perplexity scale;
- (d) a realistic accuracy null on the informative regime, with the real spread net of noise.

The test is considered calibrated if each null rejects at most 10 of 100 times. Power is also reported for the three
realistic alternatives in the table above (100 data sets each).

## Exploratory (labelled as such in the paper)

We have already seen the perplexity reversal matrix of analysis 2, so the following is exploratory.

**E1. Where reversals happen.** We estimate the density of crossings per e-fold of scale in three bands: 4M–20M,
20M–150M and 150M–1B.
- **Model.** The true-reversal rate of each pair of sizes is regressed on the number of e-folds it spans within each
  band, by non-negative least squares weighted by the number of comparisons significant at both sizes.
- **Uncertainty.** 95% intervals from 1,000 bootstrap resamples of the recipes.
- **Metrics.** Perplexity, and accuracy over its informative regime.

## Threats

- **Same models.** These are the same models as in analysis 2, so this is a replication across metrics, not across
  training runs.
- **Local search.** The order search may stop at a local optimum. A worse order adds ties and makes the null more
  conservative, not less.
- **Noise estimates.** Seed noise is estimated from three seeds, and the simulation treats these estimates as the true
  values, as in analyses 2–4.
