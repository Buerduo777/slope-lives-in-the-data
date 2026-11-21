# Pre-registered analysis 9: does reweighting within one domain change its data exponent?

Written on 2026-11-21 and committed before any model was trained on the experiment's data. The only exception is the
pipeline smoke test described below, whose losses are not part of the analysis.

**What we had already seen.**
- The results of analyses 1–8 and the theory note (`paper/theory/geometry.md`, G1–G9, with the outcome of analysis 8).
- The data statistics of the prepared corpus, listed below: articles, tokens, clusters, and the feasibility of each
  recipe without repetition.
- A throughput benchmark on random tokens.
- A design-stage calibration on synthetic curves, reported below.
- No model has been trained on Wikipedia, and no loss on these data has been computed.

## Question

Prediction 10 of the paper asks: does a full-support reweighting of one domain's training distribution change the
data exponent measured on that domain's natural distribution?
- **Quanta model.** Temperature T multiplies the exponent by a factor between 1 and T (theory note G4). The factor
  is exactly T when the clusters sort skills by frequency, and close to 1 when they do not.
- **Universality** (Liu & Gore 2026). Only the coefficient changes.
- **Why no floor is needed.** Every recipe keeps every article in the pool available, so the floor is the same for
  all recipes (G3). The exchange rate between recipes therefore needs no floor: the data one recipe needs to match
  another drifts as a power of scale if and only if their exponents differ (G2).

## Domain, data and recipes (`prepare.py`, `make_streams.py`)

- **Corpus.** English Wikipedia (`wikimedia/wikipedia`, `20231101.en`), shards 00000–00003, keeping articles with at
  least 500 characters: 553,343 articles.
- **Held-out set.** 1% of the articles at random (seed 0), 5,533 articles and 6.7M tokens, form the natural
  evaluation set. The remaining 547,810 articles (656.7M tokens) form the training pool.
- **Tokenizer.** Byte-level BPE with 8,192 tokens, trained on 50,000 pool articles. End-of-text is token 0.
- **Clusters.**
  - Features: TF-IDF of BPE unigrams, projected to 256 dimensions with a fixed Gaussian matrix.
  - Clustering: spherical k-means with C = 1,024 (seed 0). Clusters with fewer than 200,000 pool tokens are merged
    into the nearest remaining centroid, which leaves 826 clusters.
  - Natural token shares p_c range from 3.0×10⁻⁴ to 1.75×10⁻², a ratio of 57. The log-log slope of share against
    rank is −0.62 over ranks 10–413.
- **Recipes.** q_c ∝ p_c^{1/T}, with T = 2/3 (*conc*), 1 (*natural*) and 2 (*flat*). Relative to natural sampling,
  flat reweights clusters by factors from 0.29 to 2.17, and conc by 0.37 to 2.83.
- **Change from the earlier design.** T = 0.5 would need 1.59 times the tokens available in the largest clusters at
  160M tokens, so it was replaced by T = 2/3, which needs at most 0.70 times them. Flat needs at most 0.54 times.
- **Streams.** For each recipe and each seed (0, 1, 2):
  - articles are drawn without replacement and shuffled, so every prefix has composition q in expectation;
  - no article is repeated within a stream;
  - each stream holds 160M tokens;
  - the total-variation distance between each stream's composition and q is reported.

## Model and training (`train.py`; identical for every recipe)

- **Model.** A GPT with d = 512, 8 layers, 8 heads, context 512 and vocabulary 8,192: 25.2M non-embedding parameters
  (29.6M in total).
- **Optimizer.** AdamW (β = 0.9, 0.95; weight decay 0.1), peak learning rate 10⁻³, warmup 100 steps, batch 24 × 512
  tokens, gradient clipping at 1.0, bf16 autocast. The same random initialization is used for every recipe at a
  given seed.
- **Schedule.** Warmup–stable–decay. One stable run per recipe and seed. For each data size D (4.99M, 9.99M, 19.99M,
  40.0M, 80.0M and 160.0M tokens), a branch from 0.8·D decays the learning rate linearly to zero at D and is
  evaluated. Each point is therefore one pass over the first D tokens of the stream, ending in a full decay.
- No hyperparameter is tuned on any recipe.

## Evaluation

- **Main loss.** The mean token loss on the first 4M tokens of the held-out articles (natural distribution), in
  non-overlapping 512-token windows.
- **Secondary loss.** The same loss in five bins of held-out tokens, by the natural share of the article's cluster
  (quintiles of clusters by share).

## Primary analysis (`analysis9.py`)

- **The statistic.** For each reweighted recipe B (flat, conc), compared with natural sampling A, using mean losses
  over the three seeds:
  - k(D) = D_A*/D, where D_A* is the natural-sampling data size with the same loss as B at D, found by linear
    interpolation of ln D against A's loss;
  - s_B is the OLS slope of ln k on ln D, over points within A's range (at least three).
  - With power laws and a common floor, s_B = β_B/β_A − 1.
- **Null.** No change of exponent: B's curve is A's curve shifted by a constant in ln D. Seeds are simulated around
  both curves with the pooled seed SD, 5,000 replicates.
- **p-values.** One-sided in the predicted direction, with Holm's correction over the two contrasts. Intervals are 95%
  percentile intervals from a parametric bootstrap around the observed curves.

**Hypotheses.**
- **H9a (flat).** s_flat > 0 (Holm-adjusted p < 0.05).
- **H9b (conc).** s_conc < 0 (Holm-adjusted p < 0.05).

**Reading.**
- **Both supported.** Reweighting within one domain changes its data exponent in the directions the quanta model
  predicts. The multipliers 1 + s are compared with the ranges of G4: (1, 2] for flat and [2/3, 1) for conc at skill
  level, and narrower at cluster level.
- **Neither supported, and both 95% intervals inside (−0.05, 0.05).** There is no change of exponent larger than 5%
  at this scale. This is consistent with universality within the domain: reweighting changes the coefficient.
- **Anything else.** Mixed or inconclusive, reported as such.

## Secondary analyses (reported regardless)

- (i) For each bin of cluster share, the loss difference from natural sampling at each D, and the exchange-rate
  slope within the bin.
- (ii) A common-floor power-law fit L_T(D) = E + a_T D^(−β_T) to the mean curves (descriptive).
- (iii) The composition of each stream (total-variation distance to q).

## Calibration

**Design stage (synthetic, run before this plan).**
- Setup: curves L = E + a D^−β with β = 0.3; recipe B has exponent mβ and starts 0.05 nats away; three seeds; seed
  SD σ.
- Null (m = 1): the one-sided test rejects in 4–6.7% of 300 data sets, for σ = 0.005, 0.01 and 0.02 and in both
  directions.
- Power: at σ = 0.01 it is 94% for m = 1.05, 100% for m = 1.1 and 99.7% for m = 0.95. At σ = 0.02 it is 56%, 94% and
  64%.
- The estimate s recovers m − 1 without visible bias.

**Criterion.** The calibration is run again after this commit (`calibration9.py`). It passes if the null rejection
rate is at most 10% in every setting. Otherwise the test is not used, and we report this.

## Smoke test

Before the runs, `train.py` is run once on the natural stream of seed 0 with D = 0.5M and 1M tokens, to check the
pipeline. Its output is kept in `smoke/` and is not part of the analysis.

## Threats

- **Scale and regime.** The models have 25M parameters and see at most 160M tokens. Liu & Gore place training at
  such small scales in a data-sensitive early regime.
  - A change of exponent here would not show that exponents change at frontier scale.
  - No change would be the more informative result.
- **Capacity.** At fixed model size the loss also depends on capacity. If recipes used capacity differently, their
  floors could differ and bias s. The largest data size is 6.3 times the non-embedding parameter count, which keeps
  training in the data-limited regime.
- **Cluster alignment (G4).** Semantic clusters may sort skills by frequency only loosely. Here they span a factor of
  57 in share, so a small s can reflect weak alignment rather than universality. Secondary analysis (i) shows where
  the effects fall.
- **Hyperparameters.** They are fixed across recipes, not tuned per recipe (Wang et al. 2026).
- **Tokenizer.** It is trained on the natural pool, which favours natural sampling slightly, by the same amount at
  every D.
- **One domain.** The four shards are not a random sample of Wikipedia, and the result concerns this domain. With
  three seeds, the seed SD is pooled over recipes and sizes.
- **Range.** Only 1.5 decades of data are covered. A change of exponent shows up as a drift in the exchange rate
  over this range.
