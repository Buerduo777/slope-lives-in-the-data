# Pre-registered analysis: do early exponents anticipate rank reversals on DataDecide?

Written on 2026-11-21. Before writing it we looked only at the schema of
`allenai/DataDecide-ppl-results`: its columns, recipes, sizes, seeds and step ranges,
missing values, and which runs are complete. We had not computed any loss value,
ranking, gap or fit. This file is committed to git before the analysis is run, so the
commit hash serves as its timestamp. Any later deviation from this plan is reported as a
deviation.

## Hypothesis (Prediction 6 of the paper)

Take pairs of data recipes whose ranking at a decision scale is reversed at a larger target
scale. The prediction is that the reversal is already visible in exponents fitted *below* the
decision scale: the recipe that trails at the decision scale has a larger exponent than the
one that leads. The comparison is against pairs whose ranking is preserved and that had the
same gap at the decision scale.

## Data

- `allenai/DataDecide-ppl-results` on HuggingFace, file `data/train-00000-of-00001.parquet`,
  22,709 rows. Each row is a perplexity on 11 validation sets for one checkpoint, covering
  25 recipes, 14 sizes from 4M to 1B (about 100 tokens per parameter), several seeds and
  several checkpoints per run.
- A run is complete if its final step reaches at least 95% of the final step of the
  `default` seed for the same recipe and size. This leaves 3 seeds at 4M–300M and at 1B,
  and 1 seed at 530M and 750M. The 530M and 750M sizes are not used.

## Quantities

- **Loss.** L = ln(perplexity). The primary target is the mean of L over the 11 validation sets.
- **Final loss of a run.** The mean of L over the run's checkpoints with step ≥ 0.9 × the
  run's final step. This is DataDecide's convention of averaging the last 10% of checkpoints.
- **L(r, N).** The mean, over complete seeds, of the final loss of recipe r at size N.
- **Scales.** The decision scale is N_d = 150M and the target scale is N_t = 1B.
- **Exponents.** We fit L(r, N) = E + A_r · N^(−e_r) jointly over all recipes, using the
  9 sizes below N_d: 4M, 6M, 8M, 10M, 14M, 16M, 20M, 60M and 90M.
  - E is a single floor shared by all recipes, constrained to 0 ≤ E < min L.
  - The fit is least squares on ln L, using the nominal size N (4e6, …, 9e7).
  - The shared floor is essential. Without it, a recipe with higher loss shows a steeper
    log–log slope even when its exponent is the same, because the apparent slope is
    e·(1 − E/L). That artifact would favour the hypothesis.
- **Pairs.** For each unordered pair, T is the recipe with higher L at N_d (it trails) and U
  is the other.
  - gap_d = L(T, N_d) − L(U, N_d), which is positive by construction.
  - Δe = e_T − e_U.
- **Outcome at the target.**
  - d_t = L(T, N_t) − L(U, N_t), and SE_t = sqrt(s_T²/3 + s_U²/3), where s is the standard
    deviation over the 3 seeds at 1B.
  - Reversed (R = 1) if d_t < −2·SE_t; preserved (R = 0) if d_t > 2·SE_t.
  - Otherwise the pair is a tie and is excluded.

## Primary test

- **Model.** Logistic regression of R on standardized Δe and standardized gap_d, over all
  decided pairs, by maximum likelihood with a ridge penalty of 1e-3 on the two slope
  coefficients so that it does not diverge under separation. The prediction is that the
  coefficient of Δe is positive.
- **Uncertainty.** 2,000 bootstrap resamples of the 25 recipes, drawn with replacement.
  - Duplicates are treated as distinct recipes, and pairs formed by two copies of the same
    recipe are excluded.
  - E and the exponents are refitted in every resample.
  - We report the 95% percentile interval of the Δe coefficient.
- **Decision rule, fixed in advance:**
  - *Supported*: coefficient > 0 and the 95% interval excludes 0.
  - *Contradicted*: coefficient < 0 and the 95% interval excludes 0.
  - *Inconclusive*: any other outcome, or fewer than 10 reversed pairs.

  The result is reported in the paper whatever it is.

## Secondary analyses (reported regardless; not used for the decision)

- **S1.** As the primary test, but with exponents from a pure power law (no floor). This
  quantifies the artifact described above.
- **S2.** The primary model on each of the 11 validation sets separately, each with its own E.
- **S3.** Exponents fitted on 4M–150M, which includes N_d.
- **S4.** Decision scale 90M (fit on 4M–60M) and 300M (fit on 4M–150M), with the same target.
- **S5.** Descriptive statistics:
  - the accuracy of single-scale ranking at N_d for this loss, i.e. the fraction of decided
    pairs that are preserved;
  - the fraction of reversed pairs, and of preserved pairs, that have Δe > 0.

## Known threats, stated in advance

- **Shared hyperparameters.** DataDecide uses one programmatic hyperparameter setting per
  size for all recipes. Rankings can flip with proxy hyperparameters (Wang et al., ICLR
  2026), so reversals can have causes other than different slopes.
- **In-distribution validation sets.** Some validation sets are in-distribution for some
  recipes, for example the Dolma subsets for Dolma-based recipes.
- **Dependent pairs.** The 300 pairs share recipes. The recipe bootstrap accounts for this
  dependence only approximately.
- **Floor estimate.** The shared floor E is estimated from small models and may be poorly
  identified.
- **Small target.** 1B is a small target scale.
