# 04 · Statement index of the nonlinear extensions

Every numbered statement of Parts C, D, F, G, H and the AC part of E, where it is stated and proved, the code that implements it, and the test that checks it. Paths:
- notes are relative to `notes/`;
- code is in `src/p6bound/nonlinear/` unless named otherwise;
- tests are in [`paper3_ac_screening/tests/`](../../paper3_ac_screening/tests/).

The linear statements (Parts A, B, and E in DC) are in [the linear statement index](../../paper2_beyond_branches/docs/03_statement_index.md).

The original paper's statements (Prop. 1 – Thm. 6) are indexed in [`paper1_linear_bounding_sets/guide/00_reading_guide.md`](../../paper1_linear_bounding_sets/guide/00_reading_guide.md).

## Part C: AC screening tests (`nonlinear/part_c_ac_formulation.md` §3)

| Statement | Content | Code | Test |
|---|---|---|---|
| Theorem C1 | low-rank outage models without symmetry; two-sided coupling | `cim.CIM`, `polar.Polar.coupling` | `test_cim_pair_formula_coupling_and_enclosure` |
| Theorem C2 | componentwise Kantorovich (base-point majorant) | `cim` | same |
| Theorem C2′ | chord test with the fixed pair matrix (Woodbury only) | `cim.CIM.enclose_tiers` | `test_chord_refresh_and_post_base_certify_hard_pairs` |
| Theorem C2″ | bus-local low-rank refresh; post-k reference point | same | same |
| Theorem C3 | edge-space (polar) enclosure from the linear prediction | `polar.Polar.enclose` | `test_polar_edge_enclosure_and_apriori_bound` |
| Proposition C3′ | magnitude differences `d_b = v_f − v_t` as edge coordinates | `polar` (`forms=`) | `test_polar_rigorous_defect_difference_form_and_islanding` |
| Theorem C4 | the a priori pair test from single-element quantities | `apriori.APriori` | `test_polar_edge_enclosure_and_apriori_bound` |
| Theorem C4′ | overlap form of C4 (`part_f_ac_exact_search.md` F.7) | `apriori` | — (superseded by F1) |
| Lemma R1 | an approximate inverse encloses the true one within a rank-one term | `rounding.DenseDefect` | `test_rounding_lemmas_bound_true_errors` |
| Lemma R2 | the defect passes through any Woodbury update | `rounding.WoodburyDefect` | same |
| Theorem C5 | C2′, C2″, C3, C4 hold for the exact model with proved rounding | `rigorous=True` in `Polar`, `CIM`, `APriori` | `test_polar_rigorous_defect_difference_form_and_islanding` |
| Margin law M1–M4 | the rounding margin predicted by `cond_abs(J)` | — | `paper3_ac_screening/scripts/c12_margin.py` |

## Part D: AC N-1-1 with redispatch (`nonlinear/part_d_ac_adjustment.md`)

| Statement | Content | Code | Test |
|---|---|---|---|
| Definition D1 | security of a first contingency | `acadjust.ACAdjust` | — |
| Lemma D1 | criteria bounds over a rigorous enclosure | `acadjust.criteria_bounds` | `test_ac_adjust_secure_witness_is_sufficient_and_certified` |
| Theorem D1 | proven security: a control and an enclosure of every scenario within limits | `ACAdjust.certify` | same |
| Lemma D2, Theorem D2 | polyhedral outer approximation; relaxation proof of insecurity | `ACAdjust.relax` | `test_ac_adjust_relaxation_contains_ac_point_and_safe_bound` |
| Theorem D3 | rigorous infeasibility bound from an approximate dual | `ACAdjust.safe_bound` | same |
| Lemma D3, Lemma D4 | current cuts; clique PSD cuts | `ACAdjust.conic_cuts` | `test_ac_adjust_tightening_cuts_hold_at_ac_points` |
| Theorem D4 | witnesses in the relaxation | `ACAdjust.witness` | `test_ac_adjust_witness_keeps_proof_on_timeout` |
| Definition D2 | sufficient partner set (secure witnesses) | `ACAdjust.secure_witness` | `test_ac_adjust_secure_witness_is_sufficient_and_certified` |
| Algorithms D1, D2 | SLP with constraint generation; deciding one first contingency | `ACAdjust.slp`, `ACAdjust.first` | `test_ac_adjust_grad_all_and_minimax_descent` |

## Part F: the AC-exact search (`nonlinear/part_f_ac_exact_search.md`)

| Statement | Content | Code | Test |
|---|---|---|---|
| F-T1 | the search equals brute-force AC (violated criteria, `S_min`, ties) | `acsearch.ACVoltageSearch` | `test_search_matches_brute_force_on_subset`, `test_keys_bound_brute_force_ac` |
| Proposition F1 | per-pair second-order gain | `APriori.pair_gain` | `test_apriori_pair_gain` |
| Proposition F2 | any interaction profile `d ≥ ζ_k + ζ_j` is valid (shaped profile) | `APriori.shaped_profile` | `test_apriori_shaped_profile` |
| Proposition F3 | Cauchy–Schwarz split for any `a_k, a_j < 1` | `APriori._scan_shaped` | same |
| Proposition F4 | exact expansion (α = 1, no PSD shift) | `APriori._scan_el` (`split="exact"`) | `test_apriori_exact_expansion` |
| Proposition F5 | componentwise test of the vector inequality | `APriori._vec_root` | `test_apriori_componentwise_neumann` |
| Proposition F6 | Neumann profile | `APriori._scan_el` (`neumann=`) | same |
| Proposition F7 | direct pair test with the rank-8 Woodbury bound | `APriori.pair_direct`, `_ninv`, `_gp8`, `certify` | `test_apriori_direct_pair` |
| Proposition F8 | dense direct test: signed pair matrix and linear step with rigorous error terms (F.16) | `APriori(dense=True)`, `_gdense`, `pair_direct` | `test_apriori_direct_dense` |

## Part G: generality and reactive limits (`nonlinear/part_g_nonlinearity_index.md`)

| Statement | Content | Code | Test |
|---|---|---|---|
| G.8 protocol | soundness (theorem), exactness (follows), coverage (network-dependent), kept apart | — | `paper3_ac_screening/scripts/g6_soundness.py` |
| Proposition G2 | the outage contraction factor is invariant under diagonal rescaling (units, per-unit bases) | `polar.Polar.enclose` (`spec`) | `paper3_ac_screening/scripts/g11_invariance.py` |
| Proposition G1 | Q-consistency of a screened-out pair: no generator changes type | `qlim.QCheck` | `paper3_ac_screening/scripts/g10_qcheck.py` (Newton check) |
| F.15 directional Q check, switched base | `|h^p E J_p^-1| Rhat` per PV bus; the direct test and Q check on the base with the predicted switch set held | `qlim.QCheck.directional`, `switched_case`, `screen_switched` | `test_qcheck_directional_and_switched_base` |
| F.14 evaluation | Newton with switching, enclosure of the switched model, consistency check | `qlim.evaluate_limited`, `base_enclosure`, `bus_q_interval` | `test_evaluate_limited_matches_switching_newton` |
| PV → PQ reference | the limited power flow | `qlim.newton_qlim`, `ac.ACCase(qlim=True)` | `test_qlim_switching` |

## Part H: wall clock, the proof after the solve, sections, speed (`nonlinear/part_h_wallclock_sections.md`, `nonlinear/part_h9_speedups.md`)

| Statement | Content | Code | Test |
|---|---|---|---|
| H.3 post-solve lemma | the super-solution Lemma centred at a Newton solution, with the derivative bound \|R(y) − R(y′)\| ≤ 2 Q_B(t, \|y − y′\|) | `APriori.pair_post`, `rhat_bil` | `test_pair_post_and_bilinear` |
| Proposition H1 | a two-terminal zone with zero-injection interior buses is exactly one two-port after Kron reduction (rank 1 in DC, rank ≤ 4 in AC) | `sections.expand`, `kron`, `solve_outage` | `test_sections_kron_equivalence` |
| H.5 block bound | \|P\| exact on a block of exposed rows and columns, \|M0\| + \|F^s\|\|N_c⁻¹\|\|W^s\| elsewhere, with the F.16 rounding terms | `APriori._gdense` (`block=`), `_PairOp.mv` | `test_pair_operator_and_tabled_linear_step` |
| H.6 family lemma | a strict super-solution of max_j a_kj + G0 R̂ + max_j F_kj \|N_kj⁻¹\| W_kj R̂ (R̂ without branch k) is one for every pair of the family | `APriori.pair_family`, `_family_batch` | `test_pair_family_is_sound` |
| H.9 excess bound | exc0 ≤ γ32 \|M0\| + (1 + γ64) r0 Erow ẑᵀ entrywise, so exc0 V needs no dense product | `APriori._e0` | `test_dense_product_bounds` |
| H.9 float32 product | fl32 of the product of rounded-up nonnegative inputs, times (1 + 2γ32_{nvar+2})(1 + 2u), bounds \|M0\| V | `APriori.absM0` | `test_dense_product_bounds` |
| H.9 tabled linear step | M0 q_p = M0 q_k + M0 q_j; \|M0\|\|q_p\| ≤ \|M0\|\|q_k\| + \|M0\|\|q_j\| (and dq alike) | `APriori._direct_tables`, `_PairOp.linear(kj=)` | `test_pair_operator_and_tabled_linear_step` |
| H.9 compact layout | R̂ from the six distinct entries of each symmetric 3 × 3 block; same products, any summation order under `up(·, kmax)` | `APriori._terms`, `term_coef`, `term_coefs`, `_form` | `test_compact_curvature_forms_match_block_reference` |
| H.10 zone element | a set of branches removed together; isolated buses' equations replaced by x_i = x_i0; J − J₋ₑ of rank ≤ 2 × buses with the local error bound | `Polar(elements=)`, `_zone_terms`, `outage`, `newton_outage` | `test_zone_elements_exact_and_sound` |
| H.9 end to end | brute force against setup + screening + Newton on the rest, with the check that no exclusion is unsafe | — | `paper3_ac_screening/scripts/h9_endtoend.py` |
| H.11 zone in the CIM | A − A₋ₑ of a section in current-injection form (stamps on live rows, base row minus unit row on dead rows) with its local bound; the remainder majorant is zero on dead rows; the low-rank tiers apply when A − A_kj = (A − A_k) + (A − A_j) | `CIM(elements=)`, `_zone_terms`, `model`, `additive`, `_certify` | `test_cim_zones_exact_and_sound` |
| H.12 direct-pipeline search | keys from the direct test's proved intervals; evaluations by Newton (brute force's standard) or by Newton and the post-solve proof (sections: outage branches and dead-row residual) with the CIM Newton tier as fallback | `ACVoltageSearch(pipeline="direct", evaluation=)`, `APriori.pair_post` | `test_keys_bound_brute_force_ac`, `test_search_matches_brute_force_on_subset` (both pipelines), `test_search_matches_brute_force_on_sections` |
| H.13 flow key | on a box \|y − ŷ\| ≤ r of the edge coordinates, \|S_f\| ≤ (a_c + r_a)(\|z_c\| + min(separate radius, difference radius)), and S_t alike | `ACVoltageSearch._flow_keys`, `thermal=True` | `test_thermal_keys_bound_newton_and_search_matches` |
| H.14 breaker events | an additive P6 pair (a branch event removing exactly the disjoint union of its two P1 elements) has the post-event equations of the zone outage (k, j); every other pair is evaluated | `p6bound.common.breakers.Layout.event`, `ACVoltageSearch(custom=)` | `paper3_ac_screening/tests/test_breakers.py` |
| H.11 search over sections | Part F's bounding-set search over valid section pairs (connected after the outage, reference not isolated) | `ACVoltageSearch(elements=)`, `zones.Sections` | `test_search_matches_brute_force_on_sections`; `f1_acsearch.py zones=tapped` |
