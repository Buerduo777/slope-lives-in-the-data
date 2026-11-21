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
