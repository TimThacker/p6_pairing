# Reading guide

These documents explain the paper *Minimum Bounding Sets for N-1-1 Branch Contingencies Under Thermal and Voltage Limits in Linear Network Models* ([arXiv:2610.12606](https://arxiv.org/abs/2610.12606)) one part at a time.

They go further than the paper can in 10 pages:
- why each result is true;
- what each quantity means physically;
- where every number in the case studies comes from;
- what the results do and do not claim.

Numbering follows the **latest manuscript** (v2). It is unchanged from the first submitted version.

## How the paper fits together

```
                    Problem (Sec. II): smallest set S* of pairs that reproduces the worst
                    value of every violated criterion  ->  one maximizer per criterion,
                    or a minimum hitting set of the tie sets
                                       |
                 needs: a way to find each criterion's worst pair WITHOUT evaluating all pairs
                                       |
          +----------------------------+-----------------------------+
          |                                                          |
   Thermal (DC model, Sec. III)                           Voltage (energy model, Sec. V)
   cycle-space projector Q                                low-rank outage model class
   cosine c_kj, stress S_k, exposure xi_m                 coupling c_kj = ||G_kj||, s_o, gamma_o
   Prop. 1: |interaction| <= |c|/sqrt(1-|c|) xi ||s||     Thm. 5: |interaction| <= c/(1-c) ||gamma|| ||s||
   Thm. 1: constant is tight                              Thm. 5(iii): constant is tight
   Thm. 2: few strongly coupled pairs                     Thm. 4: pair formula + collapse test
          |                                                          |
          +----------------------------+-----------------------------+
                                       |
                    Best-first search (Sec. IV, Algorithm 1): weak pairs bounded by
                    separable scores w_k + w_j, strong pairs by caps; pop pairs in order of
                    bound; stop when the next bound cannot beat max(best, rating)
                    Thm. 3: exact + instance-optimal.   Prop. 2: a priori work bound
                                       |
          +----------------------------+-----------------------------+
          |                            |                             |
   Adjustment (Sec. VI)       AC equations (Sec. VII)        Case studies (Sec. VIII)
   Thm. 6: Helly witness      per-pair Newton-Kantorovich    5 systems, 0 mismatches,
   <= d+1 rows / d rows       guarantee; 5 open gaps         130-23,700x fewer evaluations
```

## Map: paper → explanation → notebook → code → data

| Paper | Explanation | Notebook | Code | Data |
|---|---|---|---|---|
| Sec. I–II, Def. 1, minimum set | [01](01_problem_and_minimum_sets.md) | [11](../notebooks/11_results_walkthrough.ipynb) | `p6bound.linear.hitting` | `results_*.json` |
| Sec. III-A, eqs. (1)–(4) | [02](02_cycle_space_algebra.md) | [01](../notebooks/01_cycle_space_projector.ipynb), [02](../notebooks/02_coupling_cosine.ipynb) | `p6bound.linear.dc` | — |
| Prop. 1, Thm. 1, Fig. 2 | [03](03_interaction_bound_and_tightness.md) | [03](../notebooks/03_interaction_bound_and_tightness.ipynb) | `p6bound.linear.bounds` | `resid_l2_*.json` |
| Thm. 2, Sec. III-D | [04](04_coupling_budget_and_multibranch.md) | [05](../notebooks/05_coupling_budget.ipynb) | `p6bound.linear.bounds` | `results_*.json` (`strong_counts`) |
| Sec. III-E, Fig. 1 | [05](05_ranking_rules_and_hidden_amplification.md) | [04](../notebooks/04_hidden_amplification_and_ranking.ipynb) | `p6bound.common.toy` | — |
| Sec. IV, Alg. 1, Thm. 3, Prop. 2, Figs. 3–4 | [06](06_best_first_search.md) | [06](../notebooks/06_best_first_search.ipynb) | `p6bound.linear.search` | `results_*.json`, `work_*.json` |
| Sec. V-A, Def. 2, Thms. 4–5 | [07](07_low_rank_outage_models.md) | [07](../notebooks/07_low_rank_models_and_inertia.ipynb) | `p6bound.linear.lowrank` | — |
| Sec. V-B, Prop. 3 | [08](08_energy_model.md) | [08](../notebooks/08_energy_model_symmetry.ipynb) | `p6bound.linear.energy`, `p6bound.linear.linearized` | `eres_*.json`, `estudy_118.json` |
| Sec. VI, Thm. 6 | [09](09_adjustment_and_helly.md) | [10](../notebooks/10_adjustment_and_helly.ipynb) | `p6bound.linear.adjustment` | `redispatch_*.json` |
| Sec. VII, eq. (14), Sec. VIII-H, Discussion | [10](10_ac_certificates_and_gaps.md) | [09](../notebooks/09_ac_fidelity_and_remainder.ipynb) | `p6bound.nonlinear.ac` | `ac_*.json/npz`, `remainder_check_118.json` |
| Sec. VIII, Tables I–III | [11](11_case_studies_explained.md) | [11](../notebooks/11_results_walkthrough.ipynb) | `p6bound.common.data` | all |
| Terms | [12](12_glossary.md) | | | |
| Extensions after v8 (not in J1): non-branch elements, adjustment, AC certificates, AC-exact search, reactive limits, corrective redispatch | extensions | [12](../../paper2_beyond_branches/notebooks/12_non_branch_elements.ipynb)–[17](../../paper3_ac_screening/notebooks/17_cross_system_robustness.ipynb) | `p6bound.linear.elements`, `adjust`, `cim`, `polar`, `apriori`, `rounding` | [Paper 2](../../paper2_beyond_branches/), [Paper 3](../../paper3_ac_screening/) |

## Theorem numbering across versions

The labels used in the paper's source map to the printed numbers as follows.

| Manuscript | Label | Content |
|---|---|---|
| Definition 1 | — | Bounding set |
| Proposition 1 | `prop:residual` | Interaction bound and energy cap (DC) |
| Theorem 1 | `thm:tight` | Tightness of the constants |
| Theorem 2 | `thm:budget` | Coupling budget and strong-pair count |
| Theorem 3 | `thm:correct` | Exactness and instance optimality |
| Proposition 2 | `thm:work` | A priori work bound |
| Definition 2 | `def:lrmodel` | Low-rank outage model |
| Theorem 4 | `thm:lrpair` | Pair formula and collapse test |
| Theorem 5 | `thm:lrbound` | Coupling and interaction (low-rank) |
| Proposition 3 | `prop:congruent` | Definiteness of the energy model |
| Theorem 6 | `thm:helly` | Helly witness bound |

## Suggested order

1. Read [01](01_problem_and_minimum_sets.md) for what is being computed and why the answer is a hitting set.
2. Read [02](02_cycle_space_algebra.md) and run notebooks 01–02. The geometry carries the rest of the paper.
3. Read [03](03_interaction_bound_and_tightness.md), [04](04_coupling_budget_and_multibranch.md) and [05](05_ranking_rules_and_hidden_amplification.md), with notebooks 03–05. These explain why a few pairs are dangerous and the rest can be bounded.
4. Read [06](06_best_first_search.md) with notebook 06, which shows how the bounds become an exact search.
5. Read [07](07_low_rank_outage_models.md) and [08](08_energy_model.md) with notebooks 07–08, which carry everything over to voltage.
6. Read [09](09_adjustment_and_helly.md), [10](10_ac_certificates_and_gaps.md) and [11](11_case_studies_explained.md) with notebooks 09–11, for the adjustment theory, AC, and the numbers.
7. The work after the paper (papers J2 and J3) is in the folders of [Paper 2](../../paper2_beyond_branches/) and [Paper 3](../../paper3_ac_screening/).
