# Part F: the AC-exact minimum bounding set (design)

Started 2026-11-24. This is item 2 of the extensions plan's next steps (`extensions_plan.md`, now `part_c_ac_formulation.md`, Sec. 4.6). The goal is to compute the minimum N-1-1 bounding set for **AC** voltage criteria. Pairs are excluded with proof, so most are never solved. This is contribution N1.1 of the dissertation map.

## F.1 What exists

- **Linear search (Algorithm 1):** exact for a linear model. The weak heap orders pairs by a separable bound `w_k + w_j`, and the strong stream holds pairs with coupling `c > ε`.
- **Per-pair AC enclosure tiers** (C2′, C2″, post-k, Newton; C3): they make any *evaluated* pair exact, at the cost of a factorization per pair or less.
- **C4 a priori layer:** for self-screening elements `k`, `j` and coupling `c`, if the scalar inequality `θ ≥ κ + β(π̄/(1−c) + θ)²` has a root and the cap box holds, then
  `|v^AC_m − v_m − Δv^L_m| ≤ ρ̃^k_m + ρ̃^j_m + θ (ζ_{k,m} + ζ_{j,m})`,
  where `Δv^L` is the polar linear prediction. Its interaction part is bounded by `hypot(ζ_k, ζ_j) π̄ / (1−c)`.

## F.2 The separable AC bound

For a voltage criterion `(m, s)` (bus `m`, s = +1 for high, −1 for low) and a pair `p = (k, j)`:

    s v^AC_p,m ≤ s v_m + s Δy^k_m + s Δy^j_m                     (singles, linear)
                + hypot(ζ_k, ζ_j)_m π̄_p / (1−c_p)               (linear interaction)
                + ρ̃^k_m + ρ̃^j_m + θ_p (ζ_{k,m} + ζ_{j,m})      (AC remainder, C4)

To make this separable, cap the pair-dependent scalars over the **weak, self-screening** pairs:
- `c_p ≤ ε` (weak, as in Algorithm 1);
- `π̄_p ≤ π̂_k + π̂_j`, with `π̂_o = max_l ‖D^L_o V_o^⊤ δ^l‖` over elements `l` (one pass over the `π` table);
- `θ_p ≤ θ̂`, where `θ̂` is the root of the scalar inequality at the worst `κ`, `β` over weak self-screening pairs. Equivalently, take θ̂ as a tunable cap and send every pair with `θ_p > θ̂` to the strong stream.

Then `hypot(ζ_k, ζ_j) ≤ ζ_k + ζ_j`, and

    s v^AC_p,m ≤ s v_m + W_k + W_j,
    W_o = s Δy^o_m + ζ_{o,m} (π̂_k + π̂_j)/(1−ε) + ρ̃^o_m + θ̂ ζ_{o,m}.

This is not yet separable: `π̂_k + π̂_j` multiplies `ζ_o`. Use `(ζ_k + ζ_j)(π̂_k + π̂_j) ≤ 2(ζ_k π̂_k + ζ_j π̂_j) + (ζ_k − ζ_j)(π̂_j − π̂_k)`, or simply bound the cross term by `ζ_k π̂_max + ζ_j π̂_max` with `π̂_max = max_o π̂_o`. Start with the `π̂_max` form (simple and valid). Tighten only if coverage requires it.

**Weak heap scores:** `W_o` per element per criterion. **Strong stream:** every pair with a non-self-screening element (C4 not self-screening for it at any α), with `c > ε`, or with `θ_p > θ̂`. It is ordered by the per-pair C4 bound where available and the C3 bound otherwise. The stream's pairs are evaluated by the tiers: enclose, then use the enclosed AC value interval.

**Exactness argument:** as in Algorithm 1. Every unevaluated pair's AC value is below its heap key. The search stops when the top key is at or below `max(L, R)`, where `L` is the best *guaranteed lower* value found. Evaluated pairs carry intervals, so ties are resolved conservatively: a pair stays in the set if its interval overlaps the best value.

## F.3 Plan and tests

1. **`p6bound/nonlinear/acsearch.py`.** Build the per-element tables (`Δy^o`, `ζ_o`, `ρ̃^o`, `π̂_o`, self-screening) from `Polar` and `APriori`. Compute the weak scores `W_o`, the strong stream, and the search loop (reusing `search.best_first` if its interface allows).
2. **Brute-force reference.** `paper1_linear_bounding_sets/results/ac_loads_{0.8,1.0}.npz` hold the AC bus voltages for all 15,502 IEEE 118 pairs. The AC minimum set per criterion follows directly.
3. **F-T1:** the AC-exact set equals the brute-force AC minimum set on IEEE 118 at λ = 0.8 and 1.0. Zero mismatches is the requirement.
4. **F-T2:** count the pairs touched (weak evaluations + strong evaluations), against 15,502 per criterion. Report how many went through which tier.
5. **ACTIVSg200:** C4 covers only 0.1% of pairs there (Sec. 4.5), so almost everything lands in the strong stream. Expect little saving until C4's coverage improves (next-steps item 1). Report it honestly.

## F.4 Risks

- **Low C4 coverage** sends most pairs to the strong stream, so the search degenerates into evaluating them. On IEEE 118, 17.7% of pairs are screened out a priori. The saving depends on how many of the remaining pairs fall below every criterion's bound.
- **θ̂ too large** makes the weak keys loose. That is tunable; measure keys against brute force.
- **Thermal criteria** need the same construction with the branch-flow remainder, via `criteria_bounds`. Do voltage first, since C4's bound is stated for voltages.

## F.5 Implementation (2026-11-24)

`p6bound/nonlinear/acsearch.py`, `ACVoltageSearch`. Choices made against the design above:

- **Per-pair scalars.** `APriori.pair_theta` returns `ok`, the smallest passing `theta` over the alpha grid, and `pibar`, without the bus vectors: O(pairs) scalars, like the DC couplings. Any passing split is valid when `rho` is replaced by `rho_light` (the largest single radius over the grid points where the element is self-screening). So the smallest `theta` can be used together with `rho_light`.
- **pihat.** `pihat_o` is the largest `pi[o, x]` over the C4 pairs containing `o`. Entries of `pi` for partners outside the pair set (bridges) are NaN and never needed.
- **Separable cross term.** `(zeta_k + zeta_j)(pihat_k + pihat_j) <= zeta_k (pihat_k + pihat_max) + zeta_j (pihat_j + pihat_max)`. The weak score is
  `W_o = s dv^o + derr_o + rho_o + zeta_o (theta_cap + (pihat_o + pihat_max)/(1 - eps))`.
- **Three streams.**
  - *Weak:* C4 passes, `c <= eps` and `theta <= theta_cap`, where `theta_cap` is the 90% quantile over C4 pairs with `c <= eps`.
  - *Capped:* C4 passes but the pair is not weak. Its key uses the pair's own scalars.
  - *Uncapped:* C4 fails. These are evaluated once, up front, and shared by every criterion.
- **Evaluation.** An evaluation is `CIM.enclose_tiers`: a guaranteed interval for every bus voltage, cached across criteria. A pair the tiers cannot enclose gets `(-inf, inf)`. It is then conservatively tied wherever it could matter, and it is reported.
- **Ties.** `tie_tol` (0 = exact). The stored reference voltages are float32, so comparisons use `tie_tol = 1e-6`. Criteria whose brute-force worst value is within 1e-6 of the limit are *borderline* and left out of the comparison: the reference cannot decide them.

**Tests** (`paper3_ac_screening/tests/test_acsearch.py`):
- F-T0: every weak and capped key bounds the brute-force AC voltage at every PQ bus, in both directions. Full IEEE 118 at λ = 1.0: 0 violations over 2,737 C4 pairs; median slack 3e-5 p.u. (capped) and 1.4e-4 (weak).
- F-T1 on a closed subset of 779 pairs with a tightened band: the violated criteria, the argbest and the minimum bounding set size all match brute force.

**Full F-T1 / F-T2, IEEE 118** (`paper3_ac_screening/scripts/f1_acsearch.py`, `paper3_ac_screening/results/f1_case118_<lam>.json`, 2026-11-25; `tie_tol = 1e-6`; 128 PQ-bus criteria):

| λ | violated (search / brute) | S_min (search / brute) | mismatches | pairs evaluated / all | weak + capped pops | flagged (no enclosed AC solution) | time |
|---|---|---|---|---|---|---|---|
| 0.8 | 12 / 12 | 7 / 7 | 0 | 12,118 / 15,502 (78%) | 105 | none | 591 s |
| 1.0 | 22 / 22 | 18 / 18 | 0 | 12,858 / 15,502 (83%) | 93 | (57, 63) | 788 s |

- F-T1 holds at both levels. No criterion is undecided once the flagged pair is set apart; with `uncertified="tie"` that one pair ties every criterion, and the set collapses to it.
- Evaluations by tier at λ = 1.0: C2′ 10,241; refresh 2,412; post-k 195; Newton 9; not enclosed 1.
- Almost all of the time is in the up-front evaluation of the 12,765 uncapped pairs.

## F.6 What limits the saving: C4 coverage (2026-11-25; superseded in part by F.7)

On IEEE 118 the search evaluates only 93 (λ = 1.0) and 105 (λ = 0.8) of the 2,737 and 3,489 pairs that C4 covers. That is, about 96% of covered pairs are excluded without evaluation. The overall saving (17% and 22% fewer pair evaluations) therefore equals the coverage almost exactly. Raising coverage is the lever.

**Cap box.** Sweep over `cap_th` ∈ {0.1, 0.2, 0.3, 0.5} × `cap_v` ∈ {0.03, 0.06, 0.1, 0.15} at λ = 1.0: coverage moves only between 14.9% and 20.0% (best: 0.1 / 0.06). About 110 of 186 elements are self-screening in every setting. The cap box is not the limit.

**Convex split.** Self-screening elements against a single α (singles only; cap 0.1 / 0.06):

| α | 0.25 | 0.49 | 0.7 | 0.9 | 0.99 |
|---|---|---|---|---|---|
| self-screening | 81 | 113 | 126 | 137 | 139 |

The `1/α ≥ 2` amplification costs 26 self-screening elements. Self-screening pairs go from about 37% to about 56% of all pairs. An overlap term (next) could therefore roughly double coverage. 47 elements stay non-self-screening even at α → 1; for those, the remaining lever is recursion from the post-k base.

**Overlap term, idea.** `Rhat` is a convex quadratic with nonnegative coefficients, so `Rhat(x + y + z)` expands exactly into the three diagonal terms plus bilinear cross terms `2B(·,·) ≥ 0`. The cross terms between the two single boxes are small when the elements' boxes have little overlap, and this is the common case for distant elements. A theorem replacing the convex split with this expansion keeps `alpha = 1` for the singles and puts all the pair dependence into `B(t~_k, t~_j)`, `B(t~_o, zeta)` and `B(zeta, zeta)`. The open question is the cost. `B(t~_k, t~_j)` is a pair quantity, so it needs either a separable bound or a sparse evaluation over overlapping supports. This needs a derivation before code.

## F.7 The overlap term, and the per-pair gain that replaced it (2026-11-25)

**Setting.** C4 shows `t = t~^k + t~^j + u z` (with `z = zeta_k + zeta_j` and `u = pibar' + theta`) is a strict super-solution of `t = a^p + G_p Rhat_p(t)`. It does this by bounding `Rhat_p(x + y + uz)`, `x = t~^k`, `y = t~^j`, with the convex split `Rhat(x)/a_k + Rhat(y)/a_j + u^2 Rhat(z)/a_e`. All pair corrections are then pushed through `G_p` as scalar multiples of `z`. The scalar condition is `4 beta q0 < 1`, with `q0 = kappa + pibar'` and `beta = gain / a_e`.

**Exact expansion.** Write `Rhat(x) = Q(x, x)`, where `Q` is the symmetric bilinear form of the term list. Per equation, `Q` is a sum of diagonally dominant 3x3 blocks with nonnegative entries, plus diagonal shunt terms, so it is PSD. Two facts follow:
- `Rhat(x + y + z) = Rhat(x) + Rhat(y) + Rhat(z) + 2Q(x, y) + 2Q(x, z) + 2Q(y, z)` exactly;
- per equation, `2Q(x, z) <= tau Rhat(x) + Rhat(z)/tau` (Cauchy–Schwarz for a PSD form).

The convex split is one way of applying the second bound to all three cross terms. With weights `1/a_o = 1 + tau_o`, three-term AM-GM and the convex split give identical coefficients. So Cauchy–Schwarz gains nothing by itself, and only keeping a cross term exactly can.

**Theorem C4′ (overlap form).** Use the singles at `a_k`, `a_j`. Keep `2Q(x, y)` and `2Q(zeta_k, zeta_j)` exactly, and split `x–z` and `y–z` by Cauchy–Schwarz:
`Rhat_p(t) <= Rhat_k(x)/a_k + Rhat_j(y)/a_j + 2Q(x, y) + phi u^2 Rhat(z)`, where `phi = 1 + a_k/(1-a_k) + a_j/(1-a_j)`. Push the exact cross terms through `G_p <= G0 + zeta_k eta_k^T + zeta_j eta_j^T + z (eta_k + eta_j)^T c/(1-c)`. Then the C4 conclusion holds with `q0 = kappa + lambda_xy + pibar'` and `beta = phi * gain'`, where `G_p 2Q(x, y) <= lambda_xy z`. The proof is that of C4 with this inequality in place of the split.

**Measured on IEEE 118, λ = 1.0:**
- *Every cross term exact, singles at `a = 1`.* The `x–z` terms become linear in `u` with coefficient `gamma` (median 12). The condition needs `gamma < 1`, so this fails everywhere. The singles' self terms must stay split.
- *C4′ with separable bounds.* `G0[:, r] <= nu_o[r] zeta_o` makes every pair scalar a matrix product (`ne x terms x ne`, a few seconds). The bound on the `k–j` term is about 5x loose, from the floor of `zeta`. Coverage drops to 7.4% (C4: 17.7%).
- *C4′ with exact ratios.* Compute `max_e (G0 g)_e / z_e` per pair and grid point (about 1 ms per pair) and the coverage is 21.4%, against 18.9% for C4 on the same grid. The exact `k–j` term (median 4e-3) still exceeds `kappa` (9e-4) and sits inside `q0`, which `beta` (about 130) multiplies. The split, in contrast, pays for the same cross term through the singles' fixed points, which use `G_k` exactly.
- *Conclusion.* The overlap is real: exactly, it is about 50x smaller than what the split charges for it, measured through `G0`. But the scalar reduction puts it in the worst place. F.6's estimate that an overlap term "could roughly double coverage" was wrong. It counted self-screening pairs, but the binding condition is the discriminant: the cap box never bound in the sample.

**What binds is `gain`.** C4's gain `2 (mu_k + mu_j + sum eta_l . Rhat(zeta_o)(1 + c/(1-c)))` loses twice:
- a factor of 2 from `Rhat(zeta_k + zeta_j) <= 2 Rhat(zeta_k) + 2 Rhat(zeta_j)`;
- a sum of per-element maxima, where the pair needs one maximum (`mu_o` is attained at the floor components of `zeta_o`, which are 58% of components).

**Proposition F1 (per-pair gain).** For `z = zeta_k + zeta_j`,
`G_p Rhat(z) <= g_p z`, with `g_p = max_e (G0 Rhat(z))_e / z_e + (1 + c/(1-c)) (eta_k + eta_j) . Rhat(z)`,
and `g_p <=` the C4 gain. So C4 holds with `beta = g_p / a_e`, and every pair C4 screens out is still screened out.

*Proof.* The Woodbury bound on `G_p` applied to `Rhat(z) >= 0`, with `zeta_o <= z`. The comparison follows from `Rhat(z) <= 2 Rhat(zeta_k) + 2 Rhat(zeta_j)` (`(x + y)^2 <= 2x^2 + 2y^2` termwise, nonnegative coefficients) and `G0 Rhat(zeta_o) <= mu_o zeta_o <= mu_o z`. ∎

The cost is one product with `G0` per pair, independent of the alpha grid: under 1 s for the 15,502 IEEE 118 pairs. Rounding follows C.8: `G0` carries the Lemma R1 term, and the products and the ratio are rounded up. Implemented as `APriori(gain="pair")` and `APriori.pair_gain`. `paper3_ac_screening/tests/test_extensions_nonlinear.py::test_apriori_pair_gain` checks three things: `G_p Rhat(z) <= g_p z` against the exact pair inverse, `g_p <=` the element gain, and containment of newly screened-out pairs against Newton.

**Coverage, IEEE 118** (cap 0.3 / 0.1; share of all 15,502 pairs):

| λ | C4, grid to 0.49 | C4, grid to 0.95 | F1, grid to 0.49 | F1, grid to 0.95 |
|---|---|---|---|---|
| 1.0 | 17.7% | 18.9% | 24.5% | 26.9% |
| 0.8 | 22.5% | 24.3% | 31.2% | 34.1% |

- `g_p` / element gain: median 0.28, maximum 0.47 over the C4 pairs.
- The wider grid (0.7, 0.85, 0.95) helps pairs whose partner is self-screening only at small α.
- C4′ with exact ratios adds 1.4 points on top of F1 (28.3% union) at about 25x F1's cost. It is not implemented.
- *ζ floor:* sweeping `floor` ∈ {0.003, 0.01, 0.03, 0.1, 0.3} with the element gain gives 14.8–19.6% (best at 0.03). This is a small lever; it is not changed.

`ACVoltageSearch` now defaults to F1 with the wider grid (`ACVoltageSearch.APRIORI`).

**ACTIVSg200** (`case_illinois200`; 14,723 pairs; cap 0.3 / 0.1):

| λ | self-screening elements (grid to 0.49 / to 0.95) | C4 pairs (grid to 0.49 / to 0.95) | F1 pairs (grid to 0.49 / to 0.95) |
|---|---|---|---|
| 1.0 | 13 / 26 of 245 | 11 / 14 | 29 / 39 (0.26%) |
| 0.8 | 15 / 31 | 35 / 36 | 65 / 81 (0.55%) |

F1 multiplies the pair count by 2–3 but cannot create self-screening elements, and on ACTIVSg200 self-screening is what binds (Sec. 4.5 of the extensions plan: every self-screening element has a single-outage contraction factor of at most 0.04). Part F there would be brute force in all but name. The lever is the one already listed: per-element cap boxes at the element's own `t~^o`, where the interval Hessian is sharp. That is the next C4 item.

**Part F rerun with F1** (default `ACVoltageSearch.APRIORI`; `paper3_ac_screening/results/f1_case118_<lam>.json`, 2026-11-25):

| λ | violated (search / brute) | S_min (search / brute) | mismatches | C4-covered pairs | covered pairs evaluated | pairs evaluated / all | before F1 | time |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 22 / 22 | 18 / 18 | 0 | 4,174 (26.9%) | 344 | 11,672 / 15,502 (75%) | 12,858 (83%) | 698 s |
| 0.8 | 12 / 12 | 7 / 7 | 0 | 5,293 (34.1%) | 913 | 11,122 / 15,502 (72%) | 12,118 (78%) | 513 s |

F-T1 still holds at both levels, and (57, 63) is still the one flagged pair at λ = 1.0. The saving against brute force goes from 17% / 22% to 25% / 28%. Of the newly covered pairs, 92% (λ = 1.0) and 83% (λ = 0.8) are excluded without evaluation. The remaining cost is still the up-front evaluation of the uncovered pairs, so coverage remains the lever. Next: per-element cap boxes, which are needed for self-screening (ACTIVSg200) and which should also lift IEEE 118.

## F.8 Per-element boxes and the choice of majorant form (2026-11-25)

**Construction** (`APriori(boxes="element")`, commit 8e96f0a).
- *Box-dependent coefficients.* The majorant `Rhat` has a fixed term structure, and `term_coef(B)` gives its coefficients for any box `|y| <= B`. The Hessian bounds are nondecreasing in `B` coordinatewise (trigonometric maxima over `[phi - t, phi + t]`, `v + u`, and the diagonal-dominance shift).
- *Singles.* Each element's box starts at `1.5 a^o + 1e-3` and grows (to `max(1.5 t + 1e-3, 1.25 B)`, or doubling when Picard diverges) until the strict super-solution satisfies `t <= B`. Picard iterates rise monotonically to the minimal fixed point, so a run stops as soon as an iterate leaves the box. The lemma of C.7 holds on any box for which the majorant is valid, so a fitting `t` proves the element's single-outage bound.
- *Pairs, split `(g, h)`.* The pair box is `B = B[g,k] + B[h,j] + w z`, and `c_B >= c[g,k], c[h,j]`. Write `Rhat_B(t~^k) = Rhat_{B[g,k]}(t~^k) + D_k` with `D_k = Rhat_{c_B - c[g,k]}(t~^k) >= 0`. The single fixed point absorbs the first part exactly, and `G_p D_k <= lam(D_k) z` (Woodbury) joins `kappa`. The gain is F1's per-pair ratio with `c_B`. A pair passes when the scalar quadratic has a root `u` and `t~^k + t~^j + u z <= B`. If the root does not fit, a second try uses `w = 2u`.
- *Cost.* Three `G0` products per pair and split.
- *Check.* Containment against the stored AC voltages of IEEE 118 (429 screened-out pairs, float32 tolerance): 0 violations.

**Self-screening** (singles; α grid 0.25 / 0.49 / 0.85; `paper3_ac_screening/results/g2_boxes_*.json`):

| | global box, terminal (C4) | element boxes, terminal | element boxes, difference form | union of the two forms |
|---|---|---|---|---|
| IEEE 118 (177) | 135 | 145 | 129 | 148 |
| ACTIVSg200 (173) | 23 | 27 | 64 | 64 |
| PEGASE 1354 (100 sampled) | 43 | 44 | 59 | 59 |
| PEGASE 2869 (40 sampled) | 11 | 15 | 22 (G.11; the first run hit its 7,000 s time limit) | 22 |

- *Per-element boxes alone barely help.* The boxes shrink to about 1% of the global cap, but the dominant reactive curvature term (`2 |Im a| v^2`, terminal form) does not depend on the box.
- *They make the difference form work.* With a global box, the difference coordinates are boxed as wide as the voltages, and the form lost (C.6′). With per-element boxes they are boxed at the element's own size. On ACTIVSg200 that nearly triples the self-screening elements (23 → 64). In the `s_o` band 0.05–0.1, the share goes from 3/27 to 23/27, close to IEEE 118's behaviour.
- *On IEEE 118 the terminal form stays better.* The union of the forms is the right default: each is a valid test.

**Pairs** (all non-islanding pairs; F1 gain):

| | C4 default (global, terminal) | element boxes, terminal | element boxes, difference form | union |
|---|---|---|---|---|
| IEEE 118, λ = 1.0 | 22.9% | 22.1% | 11.3% | 25.6% (default ∪ element terminal) |
| ACTIVSg200, λ = 1.0 | 0.17% | 0.26% | 0.98% | 1.00% (all four variants, incl. global difference 0.41%) |

On ACTIVSg200 about 2,000 pairs have both elements self-screening, but only 144 pass. The pair-level second-order gain binds there too. **Self-screening was necessary but not sufficient.** The next lever for pairs is the gain itself: the interaction direction `z = zeta_k + zeta_j` with its profile floor (G.5 and F.7 point at it).

## F.9 The pair-level gain: a shaped profile and the Cauchy–Schwarz split (2026-11-25)

**Diagnosis.** Once the singles are self-screening (F.8), two things reject pairs.
1. *The second-order gain `beta`.* It is set by the ratio `max_e (G0 Rhat(z))_e / z_e`, which is attained where `z = zeta_k + zeta_j` sits at its 1% floor, far from both elements.
2. *On ACTIVSg200, the split itself.* Only 105 of 697 self-screening pairs (difference form, global box) have any admissible split. Many elements are self-screening only at α = 0.85, and the convex split needs `a_k + a_j < 1`.

**Proposition F2 (any profile `d >= z`).** In C4 every pair correction is bounded by a scalar times `z`: the linear interaction, the single cross terms `kappa`, and the corrections `D_k`. So the theorem holds with `t = t~^k + t~^j + u d` for any `d >= z`, with `beta_d = max_e (G0 Rhat(d))_e / d_e + (1 + c/(1-c)) (eta_k + eta_j) . Rhat(d)` and the remainder bound `rho^k + rho^j + theta d`.

*Shaping* (`APriori.shaped_profile`): set `d <- max(z, G0 Rhat(d) / (f beta_z))` for 4 rounds, for `f` ∈ {0.5, 0.2, 0.1, 0.05, 0.02}, and keep the smallest `beta_d`. This raises `d` only where it was held up by the floor, which costs little in `Rhat(d)`. On IEEE 118, `beta_d / beta_z` has median 0.20 (p10 0.09).

**Proposition F3 (Cauchy–Schwarz split).** Each equation's form `Q` is a sum of diagonally dominant nonnegative 3x3 blocks plus diagonal shunts, so it is PSD. Hence `2 Q(x, w) <= tau Rhat(x) + Rhat(w)/tau` per equation. With `1/a = 1 + tau`:

    Rhat_p(x + y + u d) <= Rhat_k(x)/a_k + Rhat_j(y)/a_j + 2 Q(x, y) + phi u^2 Rhat(d),   phi = 1 + a_k/(1-a_k) + a_j/(1-a_j),

for any `a_k, a_j < 1`. The k–j term is pushed through `G_p` by its exact ratio to `d`, and the scalar test becomes `theta >= kappa + lambda_xy + phi beta_d u^2`. F.7 found this form weak with `d = z`. With the shaped `d`, `lambda_xy` is measured against a profile without the floor, and the form now dominates.

*Implementation.* `APriori(gain="shaped", split="both")`, with global or per-element boxes. With element boxes, the pair box is first sized from `z`, `d` is shaped under those coefficients, and the box is rebuilt around `d`; everything is re-evaluated on the final box. `ACVoltageSearch` keeps the separable F1 test for the weak stream and uses the shaped one (a per-pair profile at each bus) for the capped keys. Tests: `test_apriori_shaped_profile` (coverage, `d >= z`, containment against stored AC), and F-T0/F-T1 in `test_acsearch.py` with the new keys.

**Coverage, IEEE 118** (cap 0.3 / 0.1; grid 0.25 / 0.49 / 0.7 / 0.85 / 0.95; global box, terminal form): F1 24.7%, shaped + convex 31.9%, shaped + both splits **39.7%**. Containment: 0 violations over 514 screened-out pairs.

**Coverage, ACTIVSg200** (`paper3_ac_screening/results/g4_shaped_case_illinois200.json`; same grid):

| box, form | self-screening | F1 | shaped, both splits |
|---|---|---|---|
| global, terminal | 26 | 0.23% | 0.39% |
| element, terminal | 32 | 0.33% | 0.58% |
| global, difference | 43 | 0.42% | 1.11% |
| element, difference | 66 | 0.98% | **3.77%** |

That is 22x the original C4 (0.17%). The ceiling set by self-screening pairs is about 14%.

**Part F rerun, IEEE 118** (`ACVoltageSearch.APRIORI`: `gain="shaped"`, grid 0.15–0.95):

| λ | violated | S_min | mismatches | C4-covered pairs (weak + capped) | pairs evaluated | F1 (F.7) | original (F.5) | time |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 22 / 22 | 18 / 18 | 0 | 6,275 (40.5%) | 9,699 (62.6%) | 75% | 83% | 843 s |
| 0.8 | 12 / 12 | 7 / 7 | 0 | 7,845 (50.6%) | 8,612 (55.6%) | 72% | 78% | 607 s |

Still exact at both levels; (57, 63) is still the one flagged pair at λ = 1.0. The search now avoids 37% / 44% of the brute-force AC evaluations, against 17% / 22% before this session.

## F.10 Part F on ACTIVSg200 (2026-11-25)

**Reference.** `f0_acref.py` solves float64 sparse Newton from the base point for all 14,723 non-islanding pairs of `setup("case_illinois200")`: 14,717 converge, with a last Newton step of at most 1.6e-11; 220 s (`paper3_ac_screening/results/ac_ref_case_illinois200_1.0.npz`). The band is `ac_vband` (N-1-calibrated). The tie and borderline tolerance is 1e-8.

**Screening test.** Per-element boxes, difference form, shaped profile with both splits (F.8, F.9); grid 0.15–0.95.

**Result** (`paper3_ac_screening/results/f1_case_illinois200_1.0_element_vdiff.json`):

| | search | brute force |
|---|---|---|
| violated criteria (of 324) | 110 | 110 |
| minimum bounding set | 25 | 25 |
| mismatches / borderline | 0 / 0 | |
| pairs without an enclosed / any AC solution | 6 | 6 (the same pairs) |
| pairs evaluated | 14,144 of 14,723 (96.1%) | 14,723 |
| time | 1,869 s | |

- *F-T1 holds on a second network,* at the reference's float64 resolution.
- *The six remaining pairs are exactly the six without an AC solution near the base point.* No pair was wrongly screened out, and none with a solution was missed.
- *The saving is 3.9%, which is C4's coverage* (149 weak + 430 capped pairs). None of the covered pairs had to be evaluated for any criterion. The method transfers in exactness; its saving on ACTIVSg200 is bounded by the a priori layer. The ceiling there is the share of self-screening pairs (about 14%), and beyond that the single-element self-screening (G.5).
- *Tier use:* C2′ 13,588; refresh 537; post-k 4; Newton 9; not enclosed 6.

## F.11 Raising self-screening: the exact expansion (2026-11-25)

**Diagnosis.** On ACTIVSg200, exact C3 encloses 133 single outages with the difference form alone, but C4 with the same form only 43 (global box) or 64–66 (per-element boxes). The α of the split is not the cause: α = 1 changes little. The cause is the **PSD shift**. On a 58-element sample with per-element boxes, 24 are self-screening with the shift, 32 with a box-weighted shift, 46 without any shift, and 49 under C3.
- In the difference form, the d–d Hessian entry is 0 and the v–d entries are large.
- Any PSD majorant with these off-diagonals must at least double the cross terms. That is the `4 b t_v t_d` bound for a 2x2 block with a zero corner.
- Fixed per-type weights for the shift do not help (ratio 0.1–10: at most ±1 self-screening element).

**Proposition F4 (exact expansion).** For any quadratic `Rhat` with nonnegative coefficients and nonnegative `x, y, d`,

    Rhat(x + y + u d) = Rhat(x) + Rhat(y) + 2 Q(x, y) + 2u [Q(x, d) + Q(y, d)] + u^2 Rhat(d)

holds exactly; no PSD form and no split are needed. So the singles can use α = 1 and the unshifted majorant. The pair test becomes

    theta >= kappa + lambda_xy + gamma u + beta_d u^2,   gamma = 2 lam(Q(t~^k + t~^j, d)),   u = pibar' + theta,

which needs `gamma < 1`. `lam` is the exact per-pair ratio to the shaped profile `d`. `gamma` is the gain of the singles' remainder in the direction `d`, roughly the two contraction factors. F.7's attempt with the same expansion failed (`gamma` median 12) because it used the separable `nu` bounds and the unshaped `z`.
- *Per-element boxes and the pair box:* the corrections are now positive parts of vector differences per equation, `max(Rhat_B(t~^k) - Rhat_{B_k}(t~^k), 0)` rounded up. This is valid for any coefficients, monotone or not, which the box-weighted shift needs.

*Implementation:* `APriori(alphas=(1.0,), gain="shaped", split="exact", shift="none", boxes="element")`. Guards refuse convex or Cauchy–Schwarz splits on an unshifted majorant. `ACVoltageSearch` now takes a list of tests: the first (a PSD one) feeds the separable weak stream, and every screened-out pair takes the smallest key over all of them. The default is `[shaped PSD (F.9), exact (F.11)]`. Test: `test_apriori_exact_expansion` (coverage, the guard, containment).

**Coverage** (all pairs; containment against the reference on about 300 screened-out pairs each: 0 violations):

| | self-screening elements | pairs, exact | best before (F.9) |
|---|---|---|---|
| ACTIVSg200, difference form | 133 / 245 (= C3's 133) | **12.1%** | 3.8% |
| IEEE 118, terminal form | 162 / 186 | **48.7%** | 39.7% |
| IEEE 118, difference form | 164 / 186 | 42.9% | |

It is also faster: setup 58 s on ACTIVSg200 (about 435 s for per-element boxes with the PSD shift), and 10 s on IEEE 118.

**Part F with both tests:**

| case | violated | S_min | mismatches | covered pairs | pairs evaluated | before (F.9 / F.10) | time |
|---|---|---|---|---|---|---|---|
| IEEE 118, λ 1.0 | 22 / 22 | 18 / 18 | 0 | 7,930 (51.2%) | 7,942 (51.2%) | 62.6% | 495 s |
| IEEE 118, λ 0.8 | 12 / 12 | 7 / 7 | 0 | 9,462 (61.0%) | 6,848 (44.2%) | 55.6% | 392 s |
| ACTIVSg200, λ 1.0 (difference form) | 110 / 110 | 25 / 25 | 0 | 1,783 (12.1%) | 12,940 (87.9%) | 96.1% | 1,911 s |

- Exact everywhere. On ACTIVSg200 the six remaining pairs are again exactly the six without an AC solution.
- *Saving against brute force:* 49% and 56% on IEEE 118 (17% and 22% at the start of 2026-11-25). On ACTIVSg200 it is 12%, still equal to coverage: none of the covered pairs needed an evaluation.
- *What bounds ACTIVSg200 now:* 133 self-screening elements give about 8,800 self-screening pairs (60%), of which 1,783 pass. The pair test, `gamma` or `beta`, binds again; self-screening no longer does.

## F.12 Tightening the pair test: componentwise check and a Neumann profile (2026-11-25)

**Diagnosis** (`paper3_ac_screening/scripts/g5_pairdiag.py`, `paper3_ac_screening/results/g5_pairdiag_case_illinois200_vdiff.json`). ACTIVSg200, difference form, exact family, first try of the pair box. 8,711 of the 14,723 pairs are self-screening, and 1,783 pass. Of the 6,928 that fail:

| reason | pairs | median `gamma` | median `beta_d` | median `kappa + lambda_xy` |
|---|---|---|---|---|
| `gamma >= 1` | 5,870 | 2.15 | 30.5 | 0.0058 |
| no root (`(1-gamma)^2 < 4 beta (q1 + pibar')`) | 611 | 0.85 | 17.0 | 0.0017 |
| pass (for comparison) | 1,783 | 0.41 | 11.4 | 0.0001 |

The linear term binds: `gamma = 2 lam(Q(t~^k + t~^j, d))`, the singles' remainder gain in the direction of the profile. The scalar test also takes each term's worst ratio to `d` separately (`kappa`, `lambda_xy`, `gamma`, `beta_d`), and these worst cases sit at different components.

**Proposition F5 (componentwise test).** Write `M(V) = G0 V + zeta_k (eta_k . V) + zeta_j (eta_j . V) + z (eta_k + eta_j) . V c/(1-c)` for the Woodbury bound of `G_p V`, `V >= 0`. Let
`A = zeta_j chi[j,k] + zeta_k chi[k,j] + z cf (chi[k,k] + chi[j,k] + chi[j,j] + chi[k,j]) + M(D_k + D_j + 2Q(x, y))`, `B = M(2Q(x + y, d))`, `C = M(Rhat(d))`.
If some `u > pibar'` satisfies `A + B u + C u^2 <= (u - pibar') d` in every component and the pair box holds, the C4 conclusion holds with `theta = u - pibar'`.

*Proof.* This is the vector inequality that F4's scalar test bounds term by term: the expansion of F4 pushed through the Woodbury bound, with the single terms written as the vectors they are before bounding them by `kappa z`. ∎

Each component is a convex quadratic in `u`, so its solution set is an interval, and `u` is the largest left end when it does not exceed the smallest right end. `u` is inflated by `1e-6`, and the inequality is re-checked as evaluated (left side rounded up, right side rounded down). The scalar test is the special case that bounds each of `A/d`, `B/d`, `C/d` by its maximum, so the componentwise test never loses a pair.

**Proposition F6 (Neumann profile).** Any `d >= z` is valid (F.9). With `L(d) = M(2Q(t~^k + t~^j, d))`, take `d = d0 + L(d0 + L(...))` (4 rounds) from the shaped `d0`. Where `L` contracts, `L(d) = d - d0 + L^4(...) < d` componentwise, so the linear term's per-component ratio is below 1 even when `gamma` (its maximum ratio to the shaped profile) is above 1. Every pair is tried with both profiles. The profile `L` is built on the first box's coefficients; the pair box and every quantity of the test are then re-evaluated on the final box.

*Implementation:* `APriori(vector=True, neumann=4)` (the defaults; used by the exact family only). `pair_theta` keeps, per pair, the variant with the smallest `theta * max d` over the voltage slots, since `theta` is not comparable across profiles. Test: `test_apriori_componentwise_neumann` (no pair lost, more than 10 points more coverage on a fifth of the IEEE 118 pairs, containment against Newton on the new pairs).

**Coverage** (all pairs; containment against the reference on the sampled screened-out pairs: 0 violations):

| | F.11 (scalar) | componentwise | + Neumann | contained, max ratio |
|---|---|---|---|---|
| IEEE 118, terminal form | 48.7% | 56.7% | **65.4%** | 81 new pairs, 0.91 |
| ACTIVSg200, difference form | 12.1% (1,783) | 15.2% (2,230) | **19.6% (2,887)** | 152 pairs, 0.87 |

Setup and pair test: 86 s on IEEE 118 (44 s before), 189 s on ACTIVSg200.

**Part F with the F.12 test** (same two-test default as F.11; reruns 2026-11-25):

| case | violated | S_min | mismatches | pairs evaluated | before (F.11) | time |
|---|---|---|---|---|---|---|
| IEEE 118, λ 1.0 | 22 / 22 | 18 / 18 | 0 | 5,755 / 15,502 (37.1%) | 51.2% | 420 s |
| IEEE 118, λ 0.8 | 12 / 12 | 7 / 7 | 0 | 4,935 / 15,502 (31.8%) | 44.2% | 338 s |
| ACTIVSg200, λ 1.0 (difference form) | 110 / 110 | 25 / 25 | 0 | 11,836 / 14,723 (80.4%) | 87.9% | 1,948 s |

- Exact everywhere. The pair without an AC solution on IEEE 118, (57, 63), and the six on ACTIVSg200 are again exactly the remaining pairs.
- *Saving against brute force:* 63% / 68% on IEEE 118 and 19.6% on ACTIVSg200. On ACTIVSg200 the saving still equals coverage.
- *What binds next:* 5,824 self-screening pairs on ACTIVSg200 still fail. Candidates: more Neumann rounds or a Perron-shaped profile for the pairs where `L` barely contracts, and an exact `G_p` (pair Woodbury) for the pairs with large coupling `c`.

## F.13 The direct pair test: the Lemma on the pair, with a rank-8 Woodbury bound (2026-11-26)

**Where the pair test loses** (`paper3_ac_screening/scripts/g8_slack.py` and a prototype). Theorem C3 on the pair's own Jacobian (`Polar.enclose`, the evaluation-level enclosure, which forms `J_p^-1`) is the ceiling for any a priori pair test of this family. I measured how far C4 is from it, then replaced one ingredient at a time (IEEE 39 at λ = 1.0, difference form, all 562 non-islanding pairs; ACTIVSg200, 300 sampled pairs):

| screening test | IEEE 39 | ACTIVSg200 |
|---|---|---|
| C4 (F.12) | 3.0% | ~20% |
| Lemma on the pair, global cap box, `G_p <= G0 + zeta eta^T` terms | 3.9% | — |
| ... with per-pair boxes (F.8 refinement) | 6.2% | 22.3% |
| ... with the rank-8 bound `G0 + F |N^-1| W` (below) | **13.9%** | **39.7%** |
| ... with the exact `|E J_p^-1|` (diagnostic, not a test) | 21.9% | 53.0% |
| ... and the exact `|y^L_p|` (diagnostic) | 30.8% | 57.0% |
| C3 on the pair (ceiling) | 40.7% | ~59% |

- Inside the C4 structure (singles plus an interaction profile), the exact `G_p` recovers only 12 of 200 failing IEEE 39 pairs: the loss there is the split itself, not the bound on `G_p`.
- Applying the Lemma to the pair directly removes the split. The Cauchy–Schwarz bound behind `zeta_o eta_o^T` is then what binds. Keeping the Woodbury correction as `R` nonnegative columns and rows, with the exact 8×8 normalized pair inverse in between, recovers most of what the exact matrix would give.
- The rest of the gap to C3 is (i) cancellation between `G0` and the correction (`|A + B| <= |A| + |B|`), which no bound built from factors can recover, and (ii) the remainder majorant `Rhat` against C3's `Rbar`.

**Proposition F7 (direct pair test).** Let `F_o = |E X_o D^R_o|` (nc × 4) and `W_o = |D^L_o W_o|` (4 × nvar), enlarged by Lemma R1. Let `N = D^L K_O D^R` be the normalized 8 × 8 pair matrix, with computed inverse `N_c^-1`. Let `rho` bound `||I - N_c^-1 N||`: the computed residual plus `||N_c^-1||` times the rounding of the normalization (as in `coupling`). Then:
- `|N^-1| <= |N_c^-1| + ||N_c^-1|| rho/(1 - rho)` entrywise;
- `|E J_p^-1| <= G0 + [F_k F_j] |N^-1| [W_k; W_j]` entrywise.

Put `a = |E(delta_k + delta_j)| + E(err_k + err_j) + hypot(zeta_k, zeta_j) pibar' >= |y^L_p|` (C.7). Suppose that, for a box `B` grown per pair as in F.8, `t <= B` satisfies `a + G Rhat_B(t) < t` strictly, with both branches removed from `Rhat`. Then the pair's AC solution exists, is unique in the box, and `|y - y^L_p| <= G Rhat_B(t)`.

*Proof.* `J_p^-1 = J^-1 + X M^-1 W` with `M^-1 = D^R N^-1 D^L` (Woodbury). Take absolute values factor by factor, then apply the C.7 Lemma with this `G`. ∎

*Implementation:*
- `APriori.pair_direct` (Picard iteration from a warm start with a loose tolerance; only the final strict inequality matters, and it is checked with the left side rounded up);
- `APriori.certify` (the scan, then the direct test on the pairs it misses; both bound `|y - y^L_p|`);
- `ACVoltageSearch` adds the direct test's bound to the keys (as a profile with `theta = 1` and no single radii), for the pairs no scan screens out;
- test `test_apriori_direct_pair`: the matrix bound dominates `|E J_p^-1|` entrywise on sampled pairs, at least 50 more pairs screened out on a seventh of IEEE 118, and the bounds contain Newton on the new pairs.

Cost: about 0.06 s per pair on ACTIVSg200 (dominated by `G0` products), applied only to pairs the scan misses.

**Held-out generality sweep with the direct test** (frozen parameters, `g6_soundness.py` `direct=1`, difference form, seven load / dispatch / voltage cells each, Newton check of up to 150 screened-out pairs per cell):

| network | nominal: scan → with direct | range over cells | checked | violations | worst ratio |
|---|---|---|---|---|---|
| RTS-24 | 22.0% → 44.6% | 29–59% | 1,050 | 0 | 0.85 |
| IEEE 30 | 17.6% → 51.0% | 38–59% | 1,050 | 0 | 0.80 |
| IEEE 39 | 3.0% → 13.9% | 6–27% | 481 | 0 | 0.82 |
| IEEE 57 | 2.0% → 10.1% | 5–16% | 1,048 | 0 | 0.80 |
| PEGASE 89 | 48.8% → 59.9% | 52–69% | 1,050 | 0 | 0.93 |
| IEEE 300 (6 of 7 cells; the shifted-dispatch base has no solution) | 16.8% → 28.3% | 15–40% | 900 | 0 | 0.91 |
| *in sample:* IEEE 118 (terminal form) | 66.4% → 82.0% | 74–86% | 1,050 | 0 | 0.97 |
| *in sample:* ACTIVSg200 | 18.8% → 44.6% | 30–54% | 1,050 | 0 | 0.81 |

In total: 0 violations in 7,679 Newton checks.

The gain transfers: 1.2–4.6× on every held-out network, 0 violations.

**Part F with the direct test** (reruns 2026-11-26):

| case | violated | S_min | mismatches | pairs evaluated | before (F.12) |
|---|---|---|---|---|---|
| IEEE 118, λ 1.0 | 22 / 22 | 18 / 18 | 0 | 3,662 / 15,502 (23.6%) | 37.1% |
| IEEE 118, λ 0.8 | 12 / 12 | 7 / 7 | 0 | 3,139 / 15,502 (20.2%) | 31.8% |
| ACTIVSg200, λ 1.0 (difference form) | 110 / 110 | 25 / 25 | 0 | 8,366 / 14,723 (56.8%) | 80.4% |

Still exact on all three. The remaining pairs are again exactly the pairs without an AC solution. The saving against brute force rises to 76% / 80% on IEEE 118 and to 43% on ACTIVSg200 (was 20%).


## F.14 Part F with generator reactive limits (2026-11-27)

The same exactness test (F-T1) under the limited model of G.9.

**Reference.** `paper3_ac_screening/scripts/f0q_acref.py`: every pair solved from the limited base (`ACCase(qlim=True)`) by Newton with PV → PQ switching. On IEEE 118, 8,610 of 15,502 pairs switch at least one generator at λ = 1.0 (8,866 at λ = 0.8). 3 pairs have no solution at λ = 1.0, none at λ = 0.8.

**Search** (`ACVoltageSearch(qlim=True)`):
- the base, the polar model and the CIM model are built on the limited base;
- a pair keeps an a priori key only if the direct test (F7) screens out it and the Q check (G1) shows that no generator changes type. All other keys are dropped, and the weak stream is restricted the same way;
- every evaluation is `qlim.evaluate_limited`:
  - Newton with switching;
  - a polar model of the switched network built at the solution;
  - Theorem C3 at its base (`base_enclosure`);
  - the consistency check of the limited model over that enclosure (`bus_q_interval` for the PV injections, and the held buses' voltages against their setpoints).

  A pair that fails any step is flagged (tier −1).
- Tests: `test_evaluate_limited_matches_switching_newton`, `test_qlim_switching`.

**Results, IEEE 118:**

| λ | violated | S_min | mismatches | flagged = no AC solution | pairs evaluated | fixed-PV model (F.13) |
|---|---|---|---|---|---|---|
| 1.0 | 43 / 43 | 25 / 25 | 0 | 3 = 3 | 11,377 / 15,502 (73.4%) | 22 violated, S_min 18 |
| 0.8 | 28 / 28 | 15 / 15 | 0 | 0 = 0 | 11,023 / 15,502 (71.1%) | 12 violated, S_min 7 |

1. **Exact with limits.** Search and brute force agree on every criterion. The flagged pairs are exactly those without a solution, so no evaluated pair failed its consistency check.
2. **Limits change the answer, not just the numbers.**
   - At λ = 1.0, every criterion violated in the fixed-PV model is still violated, and 21 more appear, all undervoltage.
   - The fixed-PV minimum set contains a worst pair for only 14 of the 43 limited criteria (11 of 28 at λ = 0.8).
   - A study without limits would therefore report a bounding set that misses most of the worst N-1-1 events.
3. **The cost is coverage.** Only Q-consistent pairs keep a key: 28% of pairs on this case (G.9). So 71–73% of pairs are evaluated, against 20–24% without limits.
   - Each evaluation takes about 0.08 s: Newton with switching plus a polar build at the solution.
   - The next lever is a key for pairs whose switching set can be bounded a priori: a screening test on the switched model of the base for generators provably at a limit, and the Q check for the rest.

## F.15 Keys for pairs whose generators switch (2026-11-27)

F.14's cost was coverage: with limits only Q-consistent pairs keep a key, so 73% of pairs were evaluated on IEEE 118 at λ 1.0. Two additions, both in `p6bound/nonlinear/qlim.py`:

**1. A directional Q check** (`QCheck.directional`, used by `check(..., directional=True)`).
- *Where the radius was.* On the pairs that pass the direct test but fail the Q check, the term `|h_i| r` (edge remainder through the absolute branch-flow gradients) was 77% of the binding radius (median). `|h| iota` was 2%, and the second-order term `R_i` 3%.
- *The bound.* The Q injection at a PV bus is a sum of branch flows that partly cancel, which `|h_i| r` ignores. Since `y - y^L_p = E J_p^-1 (-N)`, the bound `|h^p_i (y - y^L_p)| <= |h^p_i E J_p^-1| Rhat_B(t)` keeps the cancellation, at the super-solution `t` of Proposition F7. Woodbury in F7's normalized coordinates gives `|h^p E J_p^-1| <= |h^p E Z0| + exc0 + (|h^p E X D^R| + excF) |N^-1| W`. Here `exc0 = |h| (G0 - |E Z0|)` and `excF = |h| (F_o - |E X_o D^R_o|)` carry the rigorous-mode excess (Lemma R1). The pair's branches are removed from `h` exactly (`h^p`). The check uses the smaller of the two bounds.
- *Result* (IEEE 118, λ 1.0, limited base, all 15,502 pairs):
  - the Q intervals are 24% narrower (median);
  - Q-consistent pairs go from 4,163 to 4,489;
  - none of them switches under `newton_qlim`;
  - in 150 fixed-type Newton checks of the newly consistent pairs, `Q` stays inside its interval, with the worst at 0.97 of the radius.

**2. Switched base models** (`predicted_switch`, `switched_case`, `screen_switched`).
- *Prediction.* For a pair that fails the Q check, the predicted switch set `W` is the PV buses whose Q-interval midpoint lies beyond a limit. It is only a guess; on 150 sampled pairs it equals the switching Newton's set for 70.
- *The switched base.* Pairs are grouped by `W`. For each group with at least `qswitch_min = 50` pairs, `switched_case` holds `W` at its limits and re-solves the intact network with fixed types. Then a polar model and the a priori tables are built on it, the direct test runs on the group, and `QCheck` (directional) runs on that model. Its held set is the base's held buses plus `W`.
- *Why it is valid.* A pair that passes has a fixed-type solution of the switched model in the direct test's box. Every remaining PV bus is within its Q range, and every held bus, `W` included, is on the correct side of its setpoint. So it is a solution of the limited model, and its PQ voltage intervals come without Newton. This is the standard of `evaluate_limited` (existence; uniqueness only within the switched model).
- *Search.* `ACVoltageSearch(qlim=True, qswitch=True)` stores these pairs as evaluated (tier 2), and `counts()` reports them as `prescreened`, apart from the evaluations.

**Results** (`f1_acsearch.py 1.0 qlim=1` → `f1_case118_1.0_qlim_f15.json`):

| | F.14 | F.15 |
|---|---|---|
| violated criteria (search / brute) | 43 / 43 | 43 / 43 |
| `S_min` (search / brute) | 25 / 25 | 25 / 25 |
| mismatches | 0 | 0 |
| pairs evaluated (Newton with switching) | 11,377 (73.4%) | **10,359 (66.8%)** |
| pairs enclosed on a switched base | — | 693 |
| run time | 1,386 s | 1,887 s (the redispatch run shared the CPU) |

- *Groups.* 22 groups of at least 50 pairs were tried, and 6 gave pairs: buses 73 and 61 (held at `qhi`), 73, 55 and 0 (at `qlo`), and 54. Each took about 17 s.
  - *Model failures.* 4 groups failed to build a model: the polar Jacobian is singular with the bus held. 5 more fail the direct test on almost every pair.
  - *Consistency failures.* The remaining 7 pass the direct test but fail consistency. The prediction was wrong for them, or the set is incomplete.
- *Soundness.* Every interval checked contains the brute-force switching solution: all of an earlier 631-pair trial run (which used the absolute Q check), and the sampled pairs of `test_qcheck_directional_and_switched_base`. The search still matches brute force on every criterion.
- *Wall time.* Each switched model costs about as much as 200 evaluations on this case. So the saving shows in the evaluation count (the paper's metric), not in wall time on IEEE 118. At scale, an evaluation needs a dense polar build per pair, while a switched model is built once per group.

**What is left.** 3,813 of the 10,359 evaluated pairs fail the direct test itself (fixed type, limited base), and they need evaluation with or without limits. Of the pairs that pass it but are not consistent, about 3,200 straddle a limit with the centre inside it. With the directional bound already at 0.97 of the true value there, those pairs are close to a limit, and evaluating them is the honest answer. A second round of prediction, from the switched model's own Q intervals, could rescue some of the 7 consistency-failed groups.

## F.16 The dense direct pair test: keeping the cancellation (2026-11-27)

F.13 left two losses between the direct test and Theorem C3 on the pair (IEEE 39, λ 1.0: 13.9% against a ceiling of 40.7%). The first is cancellation between `E Z0` and the Woodbury correction, lost when each factor is replaced by its absolute value (21.9% with the exact `|E J_p^-1|`). The second is the bound on the pair's linear step `|y^L_p|` (30.8% with the exact one). Both were diagnostics in F.13. F.16 makes them a test.

**The matrix bound** (`APriori(dense=True)`, `APriori._gdense`). Per pair, form the computed signed matrix `Mp = M0 + F^s N_c^-1 W^s` (nc × nvar), with `M0 = E Z0`, `F^s = E X D^R`, `W^s = D^L W` as computed and `N_c^-1` the computed 8 × 8 inverse. With the rigorous tables of F.13 (`G0 >= |E Z0|`, `F >= |E X D^R|`, `W >= |D^L W|`, `|N^-1| <= Nb`), the expansion `XYZ - xyz = (X - x) Y Z + x (Y - y) Z + x y (Z - z)` gives, entrywise,

`|E J_p^-1| <= |Mp| + gamma_20 (|M0| + |F^s| |N_c^-1| |W^s|) + (G0 - |M0|) + (F - |F^s|) Nb W + |F^s| (Nb - |N_c^-1|) W + |F^s| |N_c^-1| (W - |W^s|)`.

Every term but the first is a rigorous excess of a table over its computed value (Lemma R1 for `G0`, `F`, `W`; F7's `rho` for `Nb`). The test uses the entrywise minimum of this and F7's `G0 + F Nb W`, so it is never weaker.

**The linear step.** `y^L_p = E J_p^-1 q_p` with `q_p = q_k + q_j` (the base mismatch of removing both branches). With `Graw` the bound above, `|y^L_p| <= |Mp q_p| + gamma_nvar |Mp| |q_p| + (Graw - |Mp|) |q_p| + Graw dq_p`, where `dq_p = dq_k + dq_j + u (|q_k| + |q_j|) + r0` as in `Polar.enclose`. Each coordinate takes the smaller of this and F7's `a`, and the centre and radius passed on to `QCheck` follow the same choice.

**Proposition F8.** F7 holds with `G` and `a` replaced by these bounds. *Proof:* both are entrywise upper bounds on the same exact quantities, so the Lemma applies unchanged. ∎

**Cost.** One dense nc × nvar matrix per pair, and dense matrix–vector products in the Picard iteration, applied only to pairs the scan misses. The direct test takes 1.0–1.6× longer on the small networks, 3× on IEEE 118, and 4–6× on ACTIVSg200 and IEEE 300 (screening the nominal IEEE 300 cell: 252 → 406 s).

**Generality sweep** (frozen parameters; `g6_soundness.py`, `dense=1` is now the default; seven cells each; Newton check of up to 150 screened-out pairs per cell):

| network (nominal load) | F.13 → F.16 | range over cells | checked | violations | worst ratio |
|---|---|---|---|---|---|
| RTS-24 | 44.6% → **65.7%** | 45–76% | 1,050 | 0 | 0.90 |
| IEEE 30 | 51.0% → **77.4%** | 69–89% | 1,050 | 0 | 0.87 |
| IEEE 39 | 13.9% → **30.2%** | 13–59% | 902 | 0 | 0.82 |
| IEEE 57 | 10.1% → **17.7%** | 11–27% | 1,050 | 0 | 0.92 |
| PEGASE 89 | 59.9% → **67.5%** | 57–77% | 1,050 | 0 | 0.93 |
| IEEE 300 (6 of 7 cells) | 28.3% → **37.6%** | 22–49% | 900 | 0 | 0.94 |
| *in sample:* IEEE 118 (terminal form) | 82.0% → **86.9%** | 81–93% | 1,050 | 0 | 0.99 |
| *in sample:* ACTIVSg200 | 44.6% → **57.8%** | 51–67% | 1,050 | 0 | 0.84 |

In total: 0 violations in 8,102 Newton checks. In a separate 3,000-pair check per network, every pair F.13 screens out is also screened out by F.16.

**Against the ceiling.** IEEE 39: 30.2% against 40.7% for C3 on the pair. ACTIVSg200: 57.8% against about 59%. What is left on IEEE 39 is the majorant `Rhat` against C3's `Rbar` (its own remainder on the pair's Jacobian); the matrix and the linear step are now essentially exact.

**Part F with the dense test** (`ACVoltageSearch.APRIORI` entries 2 and 3 now have `dense=True`):

| case | violated | S_min | mismatches | pairs evaluated | before (F.13) |
|---|---|---|---|---|---|
| IEEE 118, λ 1.0 | 22 / 22 | 18 / 18 | 0 | 2,659 / 15,502 (17.2%) | 23.6% |
| IEEE 118, λ 0.8 | 12 / 12 | 7 / 7 | 0 | 2,148 / 15,502 (13.9%) | 20.2% |
| ACTIVSg200, λ 1.0 (difference form) | 110 / 110 | 25 / 25 | 0 | 6,333 / 14,723 (43.0%) | 56.8% |

Still exact on all three. Run times: 578 s, 450 s and 2,601 s, with the generality sweep sharing the CPU.

**What is left.** The remainder majorant: C3's `Rbar` is the pair's own second-order remainder on its own enclosure, while `Rhat` is the interval-Hessian majorant on a box. Closing that gap would mean a per-pair Hessian bound, which costs about as much as an evaluation. At scale, the dense matrix per pair is the cost to watch (a sparse or row-restricted version for large networks is part of the scale item). The reactive-limit run of F.15 used the F.13 test; it has not been rerun with F.16.

## F.17 Scale: setup cost, the dense test as an operator, and ACTIVSg2000 (2026-11-28)

**Where the time went** (cProfile, PEGASE 1354, 20 elements).
- *Setup:* 4.4 s per element, 94% of it in the singles' Picard iteration. Each step copied the dense `|E J_o^-1|` (5,076 x 2,447) through fancy indexing and multiplied with `einsum`.
- *Dense pair test on ACTIVSg2000:* 3.7 s per pair. Most of it was elementwise passes over seven dense 8,023 x 3,610 arrays (230 MB each); the factored test took 0.05 s.

**Changes** (all exact; same flags and the same screened-out pairs):
1. *Singles.* `GR` multiplies each row with `G[i] @ v` (BLAS, on a view), and `_fixed` iterates only the rows still active. Light and per-element-light flags are identical; the self-screening radii agree to 1e-13; the differing rows are diverged ones at the 1e3 sentinel, rejected either way. A warm start of the per-element box rounds from the previous round's Picard iterate was tried; it saved no time and changed which box an element ended in, so it was dropped.
2. *Dense pair test as an operator* (`_PairOp`). Only `A = |fl(M0 + F^s N_c^-1 W^s)|` is formed (one batched matmul). The rounding part `gamma_24 (|M0| + |F^s||N_c^-1||W^s|)`, the error part `(G0 - |M0|) + (F - |F^s|) Nb W + |F^s|(Nb - |N_c^-1|) W + |F^s||N_c^-1|(W - |W^s|)` and the factored bound `G0 + F Nb W` are applied to the vector through the shared `|M0|`, `G0 - |M0|` and the rank-8 factors; the minimum with the factored bound is taken per coordinate (both bound the same nonnegative product). The linear step is `fl(M0 q + F^s(N_c^-1(W^s q)))` with radius `gamma_(nvar+24)(|M0| + |F^s||N_c^-1||W^s|)|q| + err(|q|) + bound(dq)`. Same coverage as before on IEEE 39 (30.2%) and ACTIVSg200 (57.5%), the same newly screened pairs.
3. *CI.* Islanding branches leave `K_oo` numerically singular (cond ~1e17; every other branch of the test cases is below 1.2e6), and `np.linalg.inv` raised or returned garbage depending on the LAPACK build. `single_inverse` now returns a NaN inverse above cond 1e13, which fails every test downstream.

| | before | after |
|---|---|---|
| APriori setup, IEEE 118 (all 186 elements) | 11.5 s | 4.4 s |
| APriori setup, PEGASE 1354, per element | 4.4 s | 1.1 s |
| dense pair test, ACTIVSg2000, per pair | 3.7 s | 0.48 s |
| dense pair test, ACTIVSg200, 3,000 pairs (direct part) | 80 s | 38 s |

**PEGASE 1354, nominal cell** (terminal form, 150 elements, 4,000 pairs; scan plus the dense direct test): 33.4% screened out (28.1% by the scan alone; the earlier sweep, scan only, 28.1%), 0 violations in 150 Newton checks, worst ratio 0.97. Screening took 1,272 s against 1,227 s before: setup is now cheap, and the time goes into the dense direct test on the 2,876 pairs the scan misses.

**ACTIVSg2000, first AC screening sweep** (`g6_soundness.py <path>/case_ACTIVSg2000.m form=vdiff n_pairs=1000 n_check=100`; 150 sampled elements, 1,000 pairs, frozen parameters):

| cell | screened out (scan only) | self-screening elements | checked | violations | worst ratio | screening time |
|---|---|---|---|---|---|---|
| λ 0.8 | 82.4% (66.5%) | 90% | 100 | 0 | 0.91 | 1,044 s |
| λ 1.0 | 77.3% (59.4%) | 87% | 100 | 0 | 0.90 | 1,046 s |
| λ 1.1 | 68.9% (51.9%) | 83% | 100 | 0 | 0.90 | 1,056 s |
| λ 1.2 | 63.3% (45.7%) | 79% | 100 | 0 | 0.87 | 1,130 s |
| voltage setpoints -0.02 | 74.6% (55.6%) | 86% | 100 | 0 | 0.90 | 1,061 s |
| reactive load x1.5 | 72.4% (51.9%) | 84% | 100 | 0 | 0.84 | 1,084 s |
| shifted dispatch | the base power flow does not converge | | | | | |

0 violations in 600 Newton checks, no Newton failure on a screened-out pair. Coverage on ACTIVSg2000 is higher than on any held-out network except IEEE 30, and falls with loading as everywhere else. The first nominal run, before the operator rewrite, took 2,722 s of screening for the same cell.

**What is left at scale.** The screening time per cell (about 1,050 s for 150 elements and 1,000 pairs on ACTIVSg2000) is now split between the singles' dense `|E J_o^-1|` (about 2.4 s per element) and the dense pair matrix (0.48 s per pair). Both are dense in `nc x nvar`; restricting them to the rows that matter (PQ magnitudes and the branches near the outage) is the next step for 10,000-bus systems.
