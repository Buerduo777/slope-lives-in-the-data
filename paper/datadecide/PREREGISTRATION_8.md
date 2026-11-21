# Pre-registered analysis 8: how many directions do data effects have, and does each saturate at its own rate?

Written on 2026-11-21 and committed before computing anything defined here on real data.

**What we had already seen.**
- The results of analyses 1–7 and of the exploratory analyses. In particular:
  - Analysis 7: models of different recipes do not lie on one curve; quality filters change what is learned, and
    reversals across sizes are specific to each evaluation set.
  - Analysis 2: per-set statistics (`S1_per_set` in `results2.json`) were computed and seen. They have never been
    grouped by the breadth of the sets, which H8b uses.
  - Exploratory 7: per-set differences between each filtered recipe and its parent.
- Theory note, part 2 (G5–G9): composition alone produces size profiles shared by all recipes and sets, reversals that
  require mixed targets, and exponent-shaped aggregate differences.

## Data

- The same as in analysis 7: per run, the final log-perplexity on each of the 11 sets. 12 sizes, all 25 recipes,
  three seeds. The pooled noise model of analysis 7 is used: per size, the seed covariance across sets, pooled over
  recipes.
- **Recipe-centered array:** Y_{r,e,s} = (mean over seeds of L_{r,e,s}) − (mean of that over the 25 recipes at (e, s)).
  Loss floors that are common to all recipes cancel.

## H8a: a few shared size profiles (theory note G5)

**Model.** CP(m): Y_{r,e,s} = Σ_{d=1..m} B_{r,d} A_{e,d} g_d(s) + noise. In words: m components, each with recipe
loadings, set loadings and one size profile shared by all recipes and all sets.

**Fit.**
- Weighted least squares, with weight 3/σ²_{s,e} on cell (r, e, s).
- Alternating least squares from 20 starts: one from the leading singular vectors of the unfoldings, and 19 random.
- At most 1,000 iterations per start, stopping when the relative change in RSS is below 1e−10. The best fit is kept.

**Statistic.** RSS_m, the weighted residual sum of squares.

**Null for rank m.** A parametric bootstrap from the fitted CP(m):
- Each replicate takes the fitted array, adds noise and re-centers over recipes.
- The noise is, per recipe and size, the mean of three seeds drawn from the pooled covariance Σ_s.
- The replicate is refitted with CP(m), from 5 starts (the singular-vector start and 4 random), giving RSS*_m.
- B = 200, and p_m = (1 + #{RSS*_m ≥ RSS_m}) / (1 + B).

**Decision.**
- m̂ is the smallest m in 1..6 with p_m ≥ 0.05, or 6 if there is none.
- H8a is supported if m̂ ≤ 3: three or fewer shared size profiles describe all 25 × 11 × 12 recipe-centered losses at
  the noise level. It is not supported otherwise.

**Interpretation limit.** A small m̂ shows that composition-like structure suffices. It does not rule out small
changes of exponent within domains, because to first order they look like one more shared profile (theory note, G8).

## H8b: fewer reversals on narrow sets (theory note G6)

**Per-set rate.** On each set e, ρ_e is the number of true reversals across sizes among all pairs of the 25 recipes,
divided by the number of comparisons separated at both sizes. This is the rate defined in analysis 2, with per-cell
SDs and 2 SE, pooled over all size pairs.

**Groups, fixed now.**
- Narrow (7 sets): `dolma_stack` (code), `dolma_pes2o` and `m2d2_s2orc` (academic papers), `dolma_reddit` (forum),
  `dolma_books` (books), `dolma_wiki` and `wikitext_103` (Wikipedia).
- Broad (4 sets): `pile` (22 sources), `c4_en` and `dolma_common-crawl` (web crawls), and `ice` (many genres of
  written and spoken English).

**Statistic.** Δ = (mean of ρ_e over broad sets) − (mean of ρ_e over narrow sets).

**Test.** An exact permutation test over all C(11, 4) = 330 ways of labelling 4 sets as broad:
p = #{Δ_perm ≥ Δ} / 330.

**Decision.** H8b is supported if Δ > 0 and p < 0.05.

**Reading.**
- Support means reversals concentrate where targets mix content, as composition predicts.
- No support is compatible with changes of the tail within domains, or with narrow sets that are not narrow in
  skills.

## Secondary analyses (reported regardless)

- (i) **The components of CP(m̂).** For each component:
  - its size profile, and its decay from 4M to 1B;
  - its set loadings;
  - its recipe loadings, grouped by family.
- (ii) **Reversals reproduced by the fit.** On each set, the recipe pairs whose fitted difference changes sign across
  sizes, against the pairs with true reversals in the data. Counts and overlap are reported.
- (iii) **Robustness.** H8a without 20M.

## Calibration (run and reported before the real analysis)

**Synthetic arrays.** The CP models have m_true = 1, 2 and 3 components, with:
- 25 recipes, 11 sets and the 12 real sizes;
- size profiles g_d(s) = (N_s/4M)^(−β_d), with β_d = 0.15, 0.35 and 0.6 for components 1, 2 and 3;
- recipe loadings drawn from N(0, 0.08²) nats;
- set loadings drawn uniformly from [0.5, 1.5], each with a random sign;
- the real pooled noise model (three seeds), with the array recentered over recipes.

**Procedure.** 50 arrays per m_true, the same procedure as H8a, with B = 50 and 3 starts per refit to save time.

**Criteria.**
- The procedure is calibrated if, for each m_true, the true rank is rejected (m̂ > m_true) in at most 10% of the
  arrays.
- Power is the share of arrays with m̂ ≥ m_true. It is reported.

If the procedure is not calibrated, H8a is not used, and we report this.

**H8b** needs no calibration: the permutation test is exact under exchangeability of the sets.

## Threats

- **Local minima.** CP fits can stop in local minima. The 20 starts and the calibration address this.
- **Correlated seeds.** Seed noise is correlated across sets, and the pooled covariance models it.
- **Breadth is a judgment.** The narrow/broad split is fixed above. With only 11 sets, the permutation test has
  limited power.
- **Shared sources.** Six sets are Dolma subsets. Recipes drawn from Dolma have an advantage on them, which shows up
  as a direction effect. The CP model represents this as set and recipe loadings; it is not an artefact.
