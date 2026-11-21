# Pre-registered analysis 6: which kind of non-intercept effect, and is it the hyperparameters?

Written on 2026-11-21, together with analysis 5, and committed before computing on real data anything defined here.

**What we had already seen.**
- The results of analyses 1–4.
- For the 1B models, only which checkpoints exist: every 2,500 steps up to the final step 69,369, for the three full
  seeds (`default`, `large aux 2`, `large aux 3`). We had not seen any of their values.
- From the OLMo ladder code (`scripts/ladder.py`, `DataDecide` branch), the learning-rate schedule: cosine with
  warmup, decaying to 1% of the peak over the full run.

Reversals rule out intercept-only effects (Proposition 2), but not the hyperparameters, and they do not say which
non-intercept effect is at work. This analysis asks two questions.

## Question A: do the recipes share one curve shape?

Reversals can arise in two ways.
- **One shared shape, with floor–coefficient trade-offs:** L_r(N) = a_r + b_r f(N), with f common to all recipes.
  If f is a power law, the recipes share the exponent and differ only in floor and coefficient. A recipe with a lower
  floor but a larger coefficient then wins only at scale.
- **Different shapes, for example different exponents:** L_r(N) = E + B_r N^(−β_r). To first order in β_r − β, this
  adds a component proportional to N^(−β) ln N, which no shared shape absorbs.

**Test (code: `revtest.py`, `shared_shape_test`).**
- **Model.** The shared-shape model, with f free and fitted.
- **Weights.** Each size is weighted by 1 / its pooled squared standard error.
- **Statistic.** RSS2, the weighted residual sum of squares of the best fit. In closed form, it is the sum of the
  squared singular values beyond the first of the weighted matrix after each recipe's weighted mean is removed.
- **Null distribution.** Parametric bootstrap from the fitted model, with the real per-recipe, per-size seed standard
  deviations and three seeds; B = 2,000.
- **Data.** Perplexity (mean log-perplexity over the 11 sets) at the 12 sizes, as in analysis 2.

**H6a (primary).** The shapes differ if p < 0.05. Otherwise, a shared shape suffices at this precision.

**Design stage (synthetic, real noise).**

| synthetic recipes | true reversals (median) | rejection rate |
|---|---|---|
| shared shape, floor differences with SD 0.02, 0.05 or 0.1 nats | 89, 323 and 788 | 0.00, 0.00 and 0.05 |
| exponent differences with SD 0.005 | 120 | 0.03 |
| exponent differences with SD 0.01 | 392 | 0.40 |
| exponent differences with SD 0.02 | 1,094 | 0.95 |

**Interpretation rule.** If the shapes differ, we describe the leading departure from a shared shape: its profile over
sizes, in loss units, is the second right singular vector.
- The departure is *smooth in ln N* if a quadratic in ln N explains at least half its variance over the 12 sizes
  (R² ≥ 0.5). In the design stage, synthetic exponent differences gave R² of 0.84–0.94, and noise gave less than 0.1.
- A smooth departure is what different exponents produce. A jagged one points to effects specific to some sizes, such
  as interactions between recipes and the configuration of a size.

**Secondary analyses (reported regardless).**
- (i) Excluding 20M. Its configuration differs from both neighbours: twice the depth, a smaller width and twice the
  batch size. It is also the noisiest size.
- (ii) Each of the 11 sets.
- (iii) The scores of the filter pairs of analysis 3 on the leading departure. This is descriptive.

## Question B: do rankings change within a single run?

Between sizes, the ladder changes width, depth, batch size and peak learning rate together. Hyperparameters that are
set per size but not per recipe can change rankings by themselves (Wang et al., 2026). Within one 1B run, the
architecture, batch size and schedule are fixed, and only the number of tokens grows.

**Data.**
- The 1B models, three full seeds.
- Mean log-perplexity over the 11 sets at single checkpoints; noise is the standard deviation over seeds at each
  checkpoint.

**H6b.**
- **Checkpoints.** Steps 2,500, 5,000, 10,000 and 20,000, which is 3.6B to 29B tokens. Over this stretch the cosine
  schedule keeps the learning rate between 100% and about 82% of its peak.
- **Test.** The test of analysis 5 (T, closest rank-invariant null, B = 2,000).
- **Decision.** Rankings change within the run if p < 0.05.

**Secondary analyses (reported regardless).**
- (i) Six checkpoints, adding 40,000 and the final 69,369. The learning rate falls to 1% of its peak, so schedule
  effects enter.
- (ii) The same test within the 300M runs, at steps 1,250, 2,500, 5,000 and 10,000, where the learning rate stays
  above about 90% of its peak.
- (iii) Descriptive: for the 25 filter pairs of analysis 3, within-run true reversals at the H6b checkpoints, counted
  by direction (stronger filter ahead early and behind late, or the opposite).

## Calibration (run and reported before the real analysis)

- **H6a.**
  - 100 synthetic shared-shape data sets (floor differences with SD 0.05 nats, real noise, B = 500). The test is
    considered calibrated if it rejects at most 10 times.
  - Power for exponent differences with SD 0.01 and 0.02 (100 each).
- **H6b.** Uses the test of analysis 5, whose calibration is reported there.

## Threats

- **Learning-rate schedule.** Within a run, tokens and the learning rate change together. Over the H6b checkpoints the
  learning rate moves little (from 100% to about 82% of its peak), but recipe-specific responses to it cannot be excluded.
- **Correlated noise.** Checkpoints of one run share their seed, so their noise is correlated. The bootstrap treats
  them as independent, which makes false reversals more likely in the null, so the test is conservative.
- **Shape and floor.** The shared-shape test detects exponent differences only above about 0.01. If it is not
  rejected, a floor–coefficient trade-off suffices, but small exponent differences remain possible.
- **f is free.** A rejection of the shared shape means that shapes differ. Exponent differences are one cause; others
  include curvature differences and recipe × configuration interactions. The smoothness rule distinguishes only the
  last.
