# Geometry of data effects in the decoupled quanta model

Theory note for the next round of analyses. All numbers are exact expectations from `code/theory_geometry.py`, written
to `results/theory_geometry.json`. They use K = 10^6 skills, τ = 100 and α = 0.3, as in Section 5 of the paper.

## Setting

The model is the one in Section 5 of the paper.
- Skills k = 1, 2, …
- A model trained on D i.i.d. draws from q learns skill k once it has seen it τ times.
- Evaluation set e has its own distribution p^e over skills.
- Its loss is the p^e-mass of the unlearned skills.

Two levels of rigour appear below:
- In the mean-count approximation (MC), skill k is learned iff D q_k ≥ τ.
- Exactly, E[L_e] = Σ_k p^e_k P[Bin(D, q_k) < τ].

A training distribution is *ordered* if it is non-increasing in one fixed enumeration of the skills. Recipes *share an
order* if their training distributions are ordered in the same enumeration.

## G1. One curve

**Proposition G1 (MC).** If q is ordered, the learned set is a prefix {1, …, n}, where n = n_q(D). Hence
L_e = T_e(n) := Σ_{k>n} p^e_k for every evaluation set e, whatever p^e is. All models trained on distributions that
share an order therefore lie on the curve n ↦ (T_1(n), …, T_E(n)). This curve depends only on the evaluation sets.

*Proof.* If q is non-increasing, D q_k ≥ τ holds on a prefix of the skills. ∎

**Corollaries.**
1. Every evaluation set orders all these models the same way. The order is weak in general, and strict where the sets
   put mass on the skills in between.
2. A reversal between two recipes across budgets happens when their prefix lengths cross. It then happens on every
   evaluation set at once, so the reversal is *synchronized*.
3. The relation between the losses on two evaluation sets (test-to-test) does not depend on the recipe.

Only the training distributions need a shared order; the evaluation sets are arbitrary.

**What keeps the order:**
- reweighting that preserves it, such as temperature q ∝ p^{1/T} or any change of the Zipf exponent;
- truncating the tail, that is, q_k = 0 for k > K_t;
- uniform junk, a fraction ε of draws that carry no skill.

**What breaks it:**
- removing a set of skills that is not a tail;
- reweighting groups of skills (domains) whose members are interleaved in the order, when the evaluation sets weight
  the groups differently.

**Exact check (A).**
- Setup: 7 recipes × 23 budgets (10^3 to 3×10^8), on 5 evaluation sets: Zipf with α = 0.2, 0.3 and 0.5, and two sets
  that weight even and odd skills 4:1 and 1:4.
- Ordered recipes (Zipf with γ = 0.1, 0.3 and 0.6, tail truncation at 2×10^4, 30% junk): among their 6,555 pairs of
  models, no pair is ordered differently by two sets by more than 1% on each side. The largest such disagreement is
  0.03%.
- Recipes that break the order (a domain shift that weights even skills 4:1, and a hole with skills 30–300 removed):
  299 of 6,325 pairs disagree (4.7%). Against natural sampling, each of the two recipes disagrees on 23 of 529 pairs.
- The curve is therefore not an artefact of the approximation: with exact sampling, ordered recipes stay on it to
  within 0.03%.

**Remark (several domains).** Suppose the skills fall into m domains, each with its own order, and recipes differ in
how they weight the domains. Then the learned set is a prefix in each domain, the state is (n_1, …, n_m), and models
lie on an m-dimensional surface. Evaluation sets that weight the domains differently then disagree about recipes that
weight the domains differently.

## G2. Exchange rates

**Proposition G2 (MC).** Take Zipf training distributions q_γ ∝ k^{−(1+γ)} on a shared order. The budget that reaches
prefix length n is D_γ(n) = τ ζ(1+γ) n^{1+γ}. The budget recipe B needs to match recipe A at budget D_A is

  D_B = c_AB · D_A^{κ_AB},  with κ_AB = (1+γ_B)/(1+γ_A) and c_AB = τζ(1+γ_B) · (τζ(1+γ_A))^{−κ_AB}.

So ln(D_B/D_A) is linear in ln D_A, with slope κ_AB − 1. By G1 the slope is the same on every evaluation set, and the
exponents compose: κ_AC = κ_AB κ_BC. Uniform junk ε gives D_B/D_A = 1/(1−ε) at every budget, which is a pure
intercept effect.

**Exact check (C).**
- Pairs (γ_A, γ_B) = (0.3, 0.1), (0.3, 0.6) and (0.1, 0.6), fitted over D_A ∈ [10^5, 10^8].
- The fitted κ differ from the theoretical (1+γ_B)/(1+γ_A) = 0.846, 1.231 and 1.455 by at most 3×10^−5, on every one
  of the 5 evaluation sets. The spread across sets is at most 4×10^−5.
- Composition holds to 1.6×10^−7.

This is the measurement for real data that needs no floor. The exchange rate between two recipes at equal position on
the curve, and its drift with scale, require neither a loss floor nor a fitted scaling law.

## G3. Floors

**Proposition G3 (exact).**
- (i) If q_k > 0 wherever p^e_k > 0, then E[L_e] → 0 as D → ∞. Reweighting with full support never changes the floor.
- (ii) If q_k = 0 on a set R, then E[L_e] ≥ p^e(R) at every budget.
- (iii) Uniform junk changes no floor.

*Proof.* (i) P[Bin(D, q_k) < τ] → 0 for every k with q_k > 0; apply dominated convergence. (ii) Skills in R are never
seen. ∎

**Exact check (D).**
- Truncation at 2×10^4 reaches its floor Σ_{k>2×10^4} p^e_k exactly at D = 10^9, on all 5 sets.
- It beats natural sampling at small budgets, because its draws go to the head. It falls behind between 10^8 and
  1.6×10^8 on every set. This is a "wins small, loses big" reversal, synchronized across sets as G1 requires.
- The recipe with a hole ends 0.095–0.174 above natural sampling. This is close to the evaluation mass of the hole,
  0.096–0.176.

**Consequence for testing exponents.** Removal raises floors, and floor differences produce reversals with or without
exponent differences. Only reweighting with full support isolates exponent effects.

## G4. Temperature

**Proposition G4 (MC).** Let p ∝ k^{−(1+α)} and q_T ∝ p^{1/T}, with 1 ≤ T < 1+α. Then q_T is Zipf with
1+γ = (1+α)/T, and the data exponent is β_T = α/(1+γ) = T·α/(1+α) = T·β_1. Temperature T multiplies the data exponent
by T.

**Exact check (E).** Fitted exponents over D ∈ [10^6, 3×10^8] give β_T/β_1 = 1.1000000 for T = 1.1 and 1.2000000 for
T = 1.2.

**Clusters.**
- In practice temperature is applied to clusters of documents, not to skills: q_k ∝ p_k · P(c_k)^{1/T−1}.
- Model: clusters of 100 skills, formed by sorting skills by ln p_k + σξ_k with ξ standard normal. Over the 10^6
  skills, ln p_k spans about 18.
- With T = 1.2, β/β_1 is:

  | σ | 0 | 0.5 | 1 | 2 | 4 | random clusters |
  |---|---|---|---|---|---|---|
  | β/β_1 | 1.200 | 1.199 | 1.201 | 1.176 | 1.099 | 1.050 |

- The full effect survives as long as clusters sort skills by frequency to within a factor of a few. It falls towards
  1 as they stop sorting.
- The residual 1.05 for random clusters comes from head skills that dominate their own cluster. It shrinks as the
  learned range moves into the tail.

**Consequence.** A small measured change of the exponent under reweighting by cluster has two possible readings:
universality, or clusters that do not sort skills by frequency. A controlled experiment must measure, or vary, how well
its clusters sort frequency.

## What the three positions predict for a reweighting experiment

Design: a fixed model, varying data, reweighting with full support, and evaluation on the natural distribution.

| position | data exponent under temperature T | exchange rate against natural sampling |
|---|---|---|
| frequency tail (this paper; quanta model) | T·β_1 at skill level; between β_1 and T·β_1 at cluster level (G4) | drifts: ln k is linear in ln D, with slope κ − 1 (G2) |
| universality (Liu & Gore 2026, arXiv 2606.25008) | β_1: data changes the coefficients only | constant |
| corpus statistics (Cagnetta et al. 2026, arXiv 2602.07488) | γ_H/(2β_C) of the reweighted corpus, for evaluation on that corpus; no prediction for the natural distribution | — |

Removal, as done by filters, does not discriminate between the positions. It raises floors (G3), and floor differences
produce reversals under all three.

## Predictions for DataDecide (used in PREREGISTRATION_7)

1. Recipes that differ by order-preserving reweighting, tail truncation or uniform junk lie on one curve. All 11
   evaluation sets order their models the same way, and their reversals are synchronized (G1).
2. Removing specific content leaves the curve, and the disagreements fall on the sets that weight the removed content.
   The Dolma ablations provide this as a known-answer control.
3. Quality filters: if they act as tail truncation (the exploratory reading in Section 7 of the paper), each filter
   family lies on one curve. If they remove specific content, it does not.

## Limits

- G1, G2 and G4 hold in the mean-count approximation of a model with independent skills and a sharp threshold. The
  exact expectations here confirm them. G3 is exact.
- Real recipes can differ in order for reasons the model does not contain, such as interactions between skills or the
  composition dependence of τ seen in our experiments.
- A rejected one-curve test shows that recipes change *what* is learned, but not why.
- A non-rejection is limited by the power of the test.

---

# Part 2. Several domains: composition against the target

Analysis 7 rejected one curve, even inside the quality-filter families. Part 2 develops the remark under G1: skills
fall into domains, and recipes and targets weight the domains differently.

All numbers are exact expectations from `code/theory_multidomain.py`, written to `results/theory_multidomain.json`.
The model has two domains, each with 5×10^5 skills and τ = 100:
- a *fast* domain: α = 1.0, data exponent β = 0.5, a short tail that saturates early;
- a *slow* domain: α = 0.3, β = 0.23, a long tail.

Every recipe samples naturally *within* each domain, so no domain's exponent depends on the recipe. Recipes differ
only in composition.

## G5. Shared size profiles

**Setting (MC).**
- Recipe r puts weight w_{r,d} on domain d.
- Target e puts weight π^e_d on domain d.
- Each domain is sampled naturally inside, with tail exponent α_d.
- Domain d's prefix grows as n_{r,d} ∝ (w_{r,d} D)^{1/(1+α_d)}.

Then

  L_e(D; r) = Σ_d π^e_d c_d (w_{r,d} D)^{−β_d},  with β_d = α_d/(1+α_d) and c_d = (τζ(1+α_d))^{β_d}/(α_d ζ(1+α_d)).

The state of a model is the vector of per-domain prefixes, so models lie on an m-dimensional surface, not on one
curve.

The difference between two recipes is a combination of m size profiles shared by all recipes and all targets:

  ΔL_e(D) = Σ_d A_{e,d} ΔB_d g_d(D),  with A_{e,d} = π^e_d c_d, B_{r,d} = w_{r,d}^{−β_d} and g_d(D) = D^{−β_d}.

Floors are common to all recipes in this model, so they cancel in recipe differences. This structure (recipes ×
targets × sizes, of rank m, with monotone size profiles) can be tested on DataDecide without fitting any floor.

## G6. Which targets can reverse

**Proposition G6.**
- (i) **Exact.** On a target that weights a single domain, recipes never change order, at any budget. The recipe with
  more weight on that domain is ahead throughout, because P[Bin(D, p) < τ] decreases in p.
- (ii) **MC.** On a mixed target, two recipes change order at most m − 1 times. The difference is an exponential sum
  Σ_d a_d e^{−β_d ln D}, which by Descartes' rule of signs has at most as many zeros as sign changes in its
  coefficients.

**Exact check.**
- On single-domain targets: 0 sign changes, for every pair and every budget from 3×10^2 to 3×10^9.
- On mixed targets, for budgets of 10^4 and above: at most 1 sign change per pair.
- Below 10^4, where only the first few head skills are learnable, discreteness adds up to 7 sign changes. The
  statement is therefore asymptotic for the exact model.

**Consequence.** A reversal on a narrow target requires something other than composition: a change of the tail within
that domain. A reversal on a broad target can come from composition alone.

## G7. Who wins small, and where the reversal happens

**Proposition G7 (MC, two domains).** Take two domains with β_fast > β_slow, and recipes a and b with
w_{b,fast} > w_{a,fast}. On any mixed target, b is ahead at small budgets and behind at large ones, and the two change
order at

  D*_e = [ π^e_fast c_fast (w_{a,fast}^{−β_f} − w_{b,fast}^{−β_f}) / (π^e_slow c_slow (w_{b,slow}^{−β_s} − w_{a,slow}^{−β_s})) ]^{1/(β_f − β_s)}.

The more weight a target puts on the slow domain, the earlier the reversal. Reversals are therefore *set-specific*:
the same pair of recipes reverses at different scales on different evaluation sets.

**Exact check.**
- There are 27 crossings at budgets of 10^4 and above. All go in the predicted direction, and all lie within 2% of
  D*_e.
- For the most different pair (fast weight 0.2 against 0.8), the crossing moves with the fast share of the target:
  1.8×10^5 at 0.8, 3.7×10^6 at 0.9, and 6.0×10^7 at 0.95.

This is the AutoScale pattern (Kang et al. 2025): sources with a standardized format win small and lose big. Here it
is derived from tail lengths: a short tail saturates early.

## G8. Exponent-shaped differences without any exponent difference

Recipes that differ only in composition still differ in *effective* exponent, −d ln L/d ln D, at any finite budget:
- **Converging exponents.** Five recipes (fast weight 0.2 to 0.8) on a target with a fast share of 0.9 have local
  exponents of 0.39 to 0.32 at D = 3×10^5. At 2×10^9 the range has narrowed to 0.26 to 0.24, approaching the slow
  domain's 0.23.
- **The trailing recipe looks steeper.** The recipe that trails early (fast weight 0.2) has the largest local
  exponent, and it is the one that wins later. This is the pattern of Prediction 6 of the paper, produced by
  composition alone.
- **The departure looks exponent-shaped.** Over a window of 2.4 decades (10^5 to 2.5×10^7), one shared shape explains
  99.975% of the recipe-centered variance. The remaining departure correlates with the exponent signature
  (L̄ − E)(ln D − mean) at |r| = 0.9997.

**Consequence.** The exploratory finding of the paper, that the departure from a shared shape has the form of an
exponent difference (|r| = 0.86–0.91 on DataDecide), is reproduced exactly by composition with fixed per-domain
exponents. It is not evidence that data changes exponents *within* a domain.

## G9. The optimal composition drifts toward slow domains

**Proposition G9 (MC, two domains).** The optimal weight on the faster-saturating domain decreases with the budget.

*Proof.* With a_d = π_d c_d, the first-order condition is h(w) := (1−w)^{β_s+1}/w^{β_f+1} =
(β_s a_s)/(β_f a_f) · D^{β_f−β_s}. The function h decreases in w, and the right-hand side increases in D when
β_f > β_s. ∎

**Exact check.** On a target with a fast share of 0.9, a grid search finds that the optimal fast weight falls from
0.86 at D = 3×10^3 to 0.24 at 10^9 and never increases. From D = 10^4 on, it matches the first-order condition within
the grid step of 0.02.

This is the domain-level counterpart of Proposition 7: the optimal mixture flattens toward the long tail. AutoScale
derives optimal compositions from per-domain power laws, which overlaps with this result. What the quanta model adds is
where the per-domain exponents come from: β_d is set by the tail of domain d.

## Two levels of "data changes the slope"

The question splits in two.

1. **Composition (between domains).** A recipe divides its budget among domains that saturate at different rates, and
   a target weights those domains in its own way. Composition alone produces:
   - direction effects;
   - reversals that are specific to an evaluation set;
   - aggregate curves that look exponent-shaped;
   - optimal mixtures that drift with the budget.
   All of this holds even if every domain's exponent is fixed, which is compatible with universality *within* domains
   (Liu & Gore 2026). Analysis 7 shows that this level is present in DataDecide and large: across sets, filters
   change log-perplexity at 1B by as much as removing all code does.
2. **The tail within a domain.** Does reweighting inside a domain change that domain's exponent? G4 says temperature T
   multiplies it by T; universality says it does not. DataDecide cannot answer this, because its recipes change
   composition. Only a controlled reweighting within a domain, evaluated domain by domain, can.

The answer to "does the slope live in the data?" therefore has two parts:
- At the aggregate level, the slope lives in the match between the composition of the data and that of the target.
  This is established in DataDecide and explained by G5–G9.
- Whether it also lives in the tail within a domain is open, and it is the question the controlled experiment must
  answer.

## Predictions for analysis 8 (DataDecide; to be pre-registered)

1. **Shared size profiles (G5).** The recipe-centered losses Y_{r,e}(s) = L_{r,e}(s) − mean over recipes are fitted
   by Σ_{d≤m} A_{e,d} B_{r,d} g_d(s), with monotone g_d and small m.
   - m = 1 cannot produce reversals.
   - m = 2 allows one sign change per pair and set.
   - The test is the smallest m whose residual is at the noise level.
2. **At most m − 1 reversals per pair and set (G6).** Curves with two or more true sign changes across sizes should
   be no more frequent than noise produces.
3. **Breadth (G6).** If composition drives the reversals, narrow evaluation sets show fewer reversals per comparison
   than broad ones. Changes of the tail within a domain would also produce reversals on narrow sets.
   - The classification of the sets into narrow and broad must be fixed before the counts are grouped by it.
   - The per-set totals of analysis 2 have already been seen, which the plan must disclose.
4. **Direction (G7).** In the fitted model, when two recipes reverse, the one with more weight on the faster-decaying
   profile is ahead at small sizes and behind at large ones.

**Limits.** Real domains are not discrete, and a model of rank m is an approximation. G6 (ii), G7 and G9 are
mean-count statements. They are confirmed exactly here for budgets of 10^4 and above, and they fail at budgets where
only a handful of head skills are learnable.

## Outcome of analysis 8 (added after the results; commit c892c01)

Predictions 1 and 3 above failed.
- **Prediction 1 (shared size profiles).** CP models with 1 to 6 shared size profiles leave residuals of 578 to 15.5
  times what seed noise produces. The procedure recovers one to three profiles correctly on synthetic data with the
  same noise, so the failure is not a matter of power.
- **Prediction 3 (breadth).** True reversals are not rarer on narrow sets: 3.8% on narrow sets against 3.3% on broad
  ones, with an exact permutation p = 0.62.
- Predictions 2 and 4 were not tested separately, because both depend on a low-rank fit that does not hold.

What survives from part 2 is qualitative:
- reversals specific to the evaluation set (G6, G7);
- the exponent illusion (G8);
- the drift of the optimal composition (G9).

The compact quantitative form of G5, a few saturating domains, does not describe DataDecide at its precision.
