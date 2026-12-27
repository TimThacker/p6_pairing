# 03 · Statement index of the linear extensions

Every numbered statement of Parts A, B and the DC part of E, where it is stated and proved, the code that implements it, and the test that checks it. Paths:
- notes are relative to `notes/`;
- code is in `src/p6bound/linear/` unless named otherwise;
- tests are in [`paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/`](../../paper1_linear_bounding_sets/tests paper2_beyond_branches/tests/).

The AC statements (Parts C–H, and E in AC) are in [the AC statement index](../../paper3_ac_screening/docs/04_statement_index.md). The original paper's statements (Prop. 1 – Thm. 6) are indexed in [`paper1_linear_bounding_sets/guide/00_reading_guide.md`](../../paper1_linear_bounding_sets/guide/00_reading_guide.md).

## Part A: elements that are not branches (`linear/part_a_b_elements_adjustment.md` §1)

| Statement | Content | Code | Test |
|---|---|---|---|
| Definition A1 | element = branch term `U Σ Vᵀ` (rank ≥ 0) + injection change `r` | `elements.GeneralizedModel` | `test_shift_then_remove_matches_direct_solve` |
| Theorem A1 | shift, then remove: the exact post-outage change | `GeneralizedModel.dz` | same |
| Theorem A2 | interaction bound for generalized elements | `elements` | `test_generalized_model_interaction_bound` |
| Theorem A3 | cut-space budget `Σ_b Π_bb τ_gb² = 1` | `elements.dc_generator_data` | `test_cut_space_budget_identity` |
| Theorem A4 | generator-pair interaction is first order in participation | `elements._gg_interaction` | `test_mixed_search_matches_brute_force` |

## Part B: adjustment between contingencies (`linear/part_a_b_elements_adjustment.md` §2)

| Statement | Content | Code | Test |
|---|---|---|---|
| Theorem B1 | basis bound: some witness has at most `|F| − e` rows | `adjust.Adjuster` (`b1_bound`) | `test_adjustment_reproduces_stored_study_and_basis_bound` |
| Proposition B2 | N-1 immunity in the post-k network | `adjust.Adjuster.first(..., "search")` | same |
| Proposition B3 | robust immunity over a cost level set | same | same |

## Part E in DC: corrective SC-OPF (`linear/part_e_corrective_scopf_dc.md`)

| Statement | Content | Code | Test |
|---|---|---|---|
| E.3 exactness | row and column generation equals the full LP (duality proof) | `linear.scopf.CorrectiveSCOPF` | `test_e_t2_generation_equals_full_lp` |
| E-T1 / E-T3 / E-T4 | reduction to Part B; monotone in `κ`; base outside limits restored | same | `test_e_t1_reduces_to_part_b`, `test_e_t3_relaxes_part_b_and_monotone_in_kappa`, `test_base_dispatch_outside_limits_is_restored` |
