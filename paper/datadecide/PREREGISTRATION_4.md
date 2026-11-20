# Pre-registered analysis 4: replication of analysis 2 on downstream accuracy

Written on 2026-11-21 and committed before computing anything defined here.

**What we had already seen.**
- The results of analyses 1–3, all of which were computed on perplexity.
- For `allenai/DataDecide-eval-results`, only the schema of `data/macro_avg-00000-of-00001.parquet`:
  its columns, task names, metric keys, seeds and which runs are complete.

**What we had not computed.** Any downstream metric value.

## Question

Analysis 2 found that true rank reversals grow with the scale gap. A true reversal is one that
is significant at both scales, in opposite directions. Analysis 2 also found that models of
4M–20M agree with each other far more than with larger models. Both results were on
perplexity. Here we test whether the same signature appears in the metric DataDecide uses to
make decisions: OLMES downstream accuracy.

## Data and quantities

- **Primary target.** Task `olmes_10_macro_avg`, metric `primary_metric`, which is the
  OLMES macro-averaged accuracy. Higher is better; reversals do not depend on direction.
- **Final value of a run.** The mean over checkpoints with step ≥ 0.9 × the run's final step.
- **Complete runs.** A run is complete if its final step is ≥ 95% of the `default` seed's final
  step. Unlike the perplexity table, 530M and 750M also have three complete seeds here.
- **Sizes for the primary test.** The same 12 sizes as analysis 2 (4M–300M and 1B), so that
  this is a strict replication.
- **Definitions shared with analysis 2.** Significance at |difference| > 2·SE over seeds; true
  reversals; and the weighted least-squares slope of the true-reversal rate on ln(N_b/N_a),
  weighted by the number of pairs significant at both sizes.
- **Uncertainty.** 2,000 bootstrap resamples of the recipes, and 500 for secondary analyses.

## H1 (primary)

The slope is positive.
- *Supported*: the slope is > 0 and its 95% interval excludes 0.
- *Contradicted*: the slope is < 0 and its 95% interval excludes 0.
- *Inconclusive*: otherwise.

## Secondary (reported regardless)

- **S1.** All 14 sizes.
- **S2.** The continuous proxy `correct_prob_per_char` of the same macro-average task.
- **S3.** Each of the 10 OLMES tasks separately, using `primary_metric`.
- **S4.** The forecast of analysis 2: fit on pairs of sizes up to 150M, predict the pooled
  1B-target rate.
- **S5.** Descriptive measures of small-proxy agreement:
  - the largest true-reversal rate between two sizes in 4M–20M;
  - the rates from each of 4M–20M to 1B.

## Calibration (run and reported before the real analysis)

Synthetic values keep the real per-recipe, per-size seed standard deviations of the primary
metric, with intercept-only differences: v_r(N) = c0 + (v̄(N) − c0)·exp(u_r), where u_r is
fixed per recipe. The test should rarely report *supported*.

## Threats

- **Accuracy near chance.** Small models score close to chance, so few pairs are significant
  at small sizes. This lowers power and limits how well small-proxy agreement can be measured.
- **Discrete, noisy metric.** Accuracy is discrete and noisy, and the macro average weights
  tasks equally.
- **Same models as analysis 2.** These are the same models, so this is a replication across
  metrics, not across training runs.
