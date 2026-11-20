# Pre-registered analysis 3: does stronger filtering win early and lose late?

Written on 2026-11-21 and committed before computing anything defined here. Analyses 1 and 2
had already been run, and we had seen:
- the 15 reversals from 150M to 1B (analysis 1), of which 14 were cross-family
  (DCLM-QC vs Falcon or FineWeb);
- the aggregate true-reversal rates of analysis 2.

We had not looked at reversals *within* a filtering family or at their direction.

## Hypothesis

The theory (Sections 5 and 7 of the paper) concerns training distributions that are more
concentrated than the target. Such distributions help at small scale and hurt at large scale,
and the optimal training distribution flattens with scale (Proposition 6). Stronger quality
filtering keeps fewer, more similar documents, so on broad evaluation sets it should act like
concentration.

**Prediction.** Within a filtering family, whenever the ranking of a stronger and a weaker
filter changes between two scales beyond noise, the stronger filter is the one ahead at the
smaller scale and behind at the larger scale. Changes in the opposite direction should be rare.
Under intercept-only effects there are no such changes at all, and the test needs no loss floor.

## Families and pairs (fixed from the recipe definitions of Magnusson et al., 2025)

**DCLM-Baseline family.** Each recipe is listed with the fraction of documents it keeps:
- Original: 1
- QC 20%: 0.20
- QC 10% (reproduced DCLM classifier): 0.10
- QC FW 10% (FineWeb-Edu classifier): 0.10
- QC FW 3%: 0.03
- QC 7%, FW2: the top 7% further filtered to FineWeb-Edu score ≥ 2, so below 0.07
- QC 7%, FW3: the same filtered to score ≥ 3, so stricter than FW2

The pairs, written as (weaker, stronger):
- Original vs each of the 6 QC variants: 6 pairs.
- QC 20% vs QC 10%, QC FW 10%, QC 7% FW2, QC 7% FW3 and QC FW 3%: 5 pairs.
- QC 10% vs QC 7% FW2, QC 7% FW3 and QC FW 3%: 3 pairs.
- QC FW 10% vs QC 7% FW2, QC 7% FW3 and QC FW 3%: 3 pairs.
- QC 7% FW2 vs QC 7% FW3: 1 pair.

Excluded as ambiguous or tied: QC 10% vs QC FW 10%, and QC FW 3% vs QC 7% FW2 or FW3.
That leaves 18 pairs.

**Falcon+CC family.**
- Recipes: Original (1), QC 20% (0.20), and QC 10%, QC Orig 10% and QC Tulu 10% (0.10 each).
- Pairs: Original vs each QC variant (4), and QC 20% vs each 10% variant (3).
- Ties among the 10% variants are excluded. That leaves 7 pairs.

**Total:** 25 pairs, each written as (W = weaker, S = stronger).

## Quantities

Everything below is as in analysis 2:
- mean log-perplexity over the 11 sets;
- the 12 sizes with three complete seeds;
- significance at a size means |difference| > 2·SE;
- a true reversal between N_a < N_b means significant at both sizes with a sign change.

For each pair and each of the 66 pairs of sizes, a true reversal is:
- *predicted* if S has the lower loss at N_a and W has the lower loss at N_b;
- *opposite* otherwise.

## Primary test

- **Statistic.** P = predicted / (predicted + opposite), pooled over pairs and pairs of sizes.
- **Inference.** For each recipe pair, net = #predicted − #opposite. We apply a sign test
  across the recipe pairs with net ≠ 0 (binomial, p = 1/2).
- **Decision.**
  - *Supported*: P > 0.5 and the one-sided sign-test p < 0.05.
  - *Contradicted*: P < 0.5 and the one-sided sign test in the other direction gives p < 0.05.
  - *Inconclusive*: otherwise, or if fewer than 5 recipe pairs have any true reversal.

## Secondary (reported regardless)

- **S1.** The same test on each of the 11 validation sets.
- **S2.** Descriptive: across the 25 pairs, the share in which S is significantly better than
  W at the smallest sizes (4M–20M, pooled), and the same share at 1B.
- **S3.** Each family separately.

## Threats

- **Few pairs.** 25 recipe pairs that share recipes is a small sample, and the sign test treats
  them as independent.
- **Filtering is not the same thing as concentration.** Quality filters change content in ways
  other than concentration, and evaluation sets that overlap the filters' target style can
  favour stronger filters at every scale.
- **Scale-varying hyperparameters.** Hyperparameter effects that vary with scale (Wang et al.,
  2026) can also produce reversals, in either direction.
