# Pre-registered analysis 7: do all evaluation sets order the models the same way?

Written on 2026-11-21 and committed before computing anything defined here on real data.

**What we had already seen.**
- The results of analyses 1–6 and of the exploratory analyses. These include:
  - the true reversals counted separately on each of the 11 sets (analysis 2);
  - the shared-shape test on each set (analysis 6, secondary analysis ii);
  - the exploratory floor–exponent decomposition, in which stronger filters approach a higher floor faster.
- The recipe names, the 11 evaluation sets, the seeds and the step counts.
- We have not compared evaluation sets with each other on the same models. We have not looked at orders across sets,
  at correlations of seed noise across sets, or at any recipe's profile across sets.

## Why

The theory note (`paper/theory/geometry.md`, G1) makes two claims.
- If the training distributions of some recipes share one order of skills, their models lie on one curve. Every
  evaluation set then orders all of these models the same way, and reversals between the recipes are synchronized
  across sets. This holds for reweighting that preserves the order, for truncating the tail, and for uniform junk.
- Removing specific content moves models off the curve.

This analysis asks whether quality filters move models along one curve, changing how fast they learn, or change *what*
they learn. It needs no loss floor and no fitted scaling law.

## Data

- **Per run** (recipe, size, seed): the final log-perplexity on each of the 11 sets. The final value is the mean over
  checkpoints with step ≥ 0.9 × the final step, as in analysis 1. Only complete runs are used.
- **Sizes:** the 12 sizes of analysis 2; 530M and 750M are excluded.
- **Models:** each (recipe, size) cell is one model, with three seeds.

## Families

Fixed from the recipe names before computing:
- **F_DCLM:** DCLM-Baseline and its six QC variants (7 recipes, 84 models).
- **F_Falcon:** Falcon+CC and its four QC variants (5 recipes, 60 models).
- **F_Dolma:** Dolma1.7 and its four ablations: no Flan, no Reddit, no code, and no math, code (5 recipes, 60 models).
- **F_Mix (descriptive):** DCLM-Baseline, the three DCLM/Dolma mixes, and Dolma1.7.
- **All 25 recipes (descriptive).**

## Noise model

- **Seed standard deviation:** per size and set, pooled over all 25 recipes, written σ_{s,e}. It has 50 degrees of
  freedom.
- **Correlation:** per size, the within-cell correlation matrix across the 11 sets, pooled over all 25 recipes,
  written R_s.
- **Standard error** of a cell mean: σ_{s,e}/√3.
- The pooled values are treated as known.

## Statistic

U is the number of true disagreements. Within a family, take all pairs of models (m, m′) and all pairs of sets
(e, e′). A true disagreement is a case where the difference between m and m′ is separated on both sets (|gap| > 2 SE)
and has opposite signs on the two sets.

This is the statistic T of analyses 2 and 5, with models in place of recipes and sets in place of sizes. It is computed
by `revtest.T_stat` on the transposed matrix, with the pooled σ.

## Null hypothesis and test

- **Null (one curve):** one order of the family's models holds on every set. Ties are allowed.
- **Null configuration:** the closest one-curve configuration. It consists of an order of the models, found by local
  search as in analysis 5 (`revtest.closest_invariant`), and, on each set, the isotonic regression of the model means
  onto that order. Each set is weighted by 1 / its pooled squared SE.
- **Null distribution:** a parametric bootstrap from the null configuration. Each replicate draws three seeds per
  model, with Gaussian noise that has standard deviations σ_{s,e} and correlation R_s across sets. B = 1,000.
- **p-value:** p = (1 + #{U* ≥ U}) / (1 + B).

## Hypotheses and decisions

**H7a. Positive control: does removing specific content change what is learned?** Family F_Dolma.
- Prediction 1: one curve is rejected for F_Dolma (p < 0.05).
- Prediction 2: compare each ablation with Dolma1.7. On each set, take the ablation's standardized disadvantage,
  (ablation − Dolma1.7) / the SE of the difference, averaged over 150M, 300M and 1B. The set where the ablation is
  furthest behind is predicted to be:
  - `dolma_stack` for "no code" and for "no math, code";
  - `dolma_reddit` for "no Reddit";
  - no prediction for "no Flan".
- **Decision:** H7a passes if prediction 1 holds and at least 2 of the 3 cases of prediction 2 hold.
- If H7a fails, either the test lacks power or our reading of the sets is wrong. In that case we do not read
  non-rejections in H7b as support for one curve.

**H7b. Main test: do quality filters move models along one curve?** Families F_DCLM and F_Falcon.
- **Decision:** one curve is rejected for a family if its Holm-adjusted p < 0.05, over the two families.
- If H7a passes and neither family is rejected: quality filters move models along one curve, as truncating the tail or
  order-preserving reweighting would. This is consistent with the exploratory reading of Section 7.
- If a family is rejected: its filters change what is learned, not only how fast, so the tail-truncation reading is
  wrong for that family. We then report which sets carry the disagreements.

## Secondary analyses (reported regardless)

- (i) **Per-cell noise:** the per-cell seed standard deviations instead of pooled ones, with independent noise across
  sets in the bootstrap, as in analyses 2 and 5.
- (ii) **Without 20M.**
- (iii) **Other families:** F_Mix and all 25 recipes. These are descriptive; different sources are expected to be
  rejected.
- (iv) **Synchronization of reversals across sizes** (perplexity, per set, per-cell SDs as in analysis 5):
  - Unit: a pair of recipes and a pair of sizes with a true reversal on at least one set.
  - Measure: among the sets on which the pair is separated at both sizes, the share that reverse in the majority
    direction.
  - Reported within F_DCLM, F_Falcon and F_Dolma, and across families.
- (v) **Rejected families:** the disagreements counted by pair of sets.

## Calibration (run and reported before the real analysis)

**Synthetic one-curve families.** These have the structure of F_DCLM (7 recipes) and of F_Falcon (5 recipes), with the
12 sizes, the 11 sets and the pooled noise model.
- **The curve.** On each set, the mean of the cell means over all 25 recipes at each size, linearly interpolated in
  ln N and extrapolated linearly beyond the ends. This uses averages over recipes, not the cross-set structure of
  individual recipes that is being tested.
- **Positions.** Recipe r at size s sits at u = ln N_s + a_r + b_r (ln N_s − ln N_mid), where N_mid = 63M. It takes
  the curve's value at u on every set. The offset a_r is drawn from N(0, 0.25²) and the speed b_r from N(0, b_sd²),
  with b_sd = 0.02 or 0.06.
- **Criterion.** For each family size and each b_sd, 100 synthetic families with B = 300. The test is calibrated if it
  rejects at most 10 times in each setting.

**Power.**
- The same synthetic families, plus a direction component. For each recipe, 3 sets are drawn at random, together with
  a random sign. On those sets an offset is added that grows linearly in ln N, from 0 at 4M to ±δ at 1B.
- δ = 0.01, 0.02 and 0.05 nats, with 100 families each. The rejection rates are reported.

If the test is not calibrated, it is not used, and we report this, as for analysis 4.

## Threats

- **Shared sources.** Six of the 11 sets are Dolma subsets and one is C4. Recipes drawn from Dolma or C4 have
  in-distribution advantages on those sets, and these advantages are themselves direction effects. This matters for
  F_Dolma and F_Mix. It matters less for F_DCLM and F_Falcon: both are web crawls, and no set is drawn from either.
- **Local search** may not find the closest one-curve configuration. The calibration measures the consequences.
- **Correlated seed noise** across sets is simulated with the pooled correlation. Secondary analysis (i) drops it.
- **Size-specific configurations,** such as 20M. A configuration effect shared by all recipes at a size moves them
  together and creates no disagreement between them. Secondary analysis (ii) excludes 20M.
- **Limits of the model.** One curve is a property of the quanta model with a shared order.
  - A rejection shows that recipes change what is learned, but not the mechanism.
  - A non-rejection does not prove a shared order. Direction effects below the power of the test, as measured in the
    calibration, remain possible.
- **What this analysis does not test.** It says nothing about exponents or floors. Those are tested by the exchange
  rates (theory note, G2), which will be pre-registered after this analysis, because how to define them depends on its
  result.

## Amendment 1 (2026-11-21, committed before computing anything defined here on real data)

Written while coding the calibration. Before this amendment, the only real-data quantities computed were those the
calibration section allows:
- the pooled noise model;
- per set and size, the mean over the 25 recipes, which falls with size on every set;
- the seed counts, which are 3 per cell at all 12 sizes.

**Correction to Threats.** The plan says that a configuration effect shared by all recipes at one size creates no
disagreement. That holds only between models of the same size, and the primary statistic also compares models of
different sizes. The ladder changes width, depth, batch size and learning rate between sizes. A size whose
configuration helps some sets more than others therefore creates disagreements between sizes for every recipe, even if
the recipes share one curve.

**Added: same-size test (vi).**
- **Statistic.** U_same is the sum, over sizes, of the true disagreements among the recipes at that size. It is
  computed by `revtest.T_stat` on the recipes × sets matrix of each size, with the pooled σ.
- **Null.** At each size, the closest common order of the recipes across sets, from `revtest.closest_invariant` applied
  size by size.
- **Null distribution.** A parametric bootstrap with the pooled noise model, over all sizes jointly; B = 1,000.
- Size-specific configurations cancel within a size.

**Amended decision rule for H7b.**
- One curve is rejected for a family only if both the primary test and the same-size test reject, each with Holm over
  the two families.
- If only the primary test rejects, the disagreements are attributed to size configurations, or to recipe × size
  interactions that appear only between sizes. H7b then reads as "no evidence that, at a fixed size, the filters change
  what is learned".

**H7a.** The decision is unchanged and uses the primary test. The same-size test is also reported for F_Dolma.

**Calibration.** The same-size test is calibrated on the same synthetic families, with the same criterion: at most 10
rejections in 100 per setting. Its power is reported as well.
