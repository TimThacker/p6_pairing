# Data

Every result file of the original paper's studies (J1), copied unchanged from `P6_bounding/results/`. The extension studies (after the paper) write into `data/` at the repository root.
Load any of them with `p6bound.common.data.load("<name>")`. The JSON files are plain dictionaries and lists, and the NPZ files are NumPy archives.

Case tags: `case118` = IEEE 118, `case_illinois200` = ACTIVSg200, `case1354pegase` = PEGASE 1354, `case2869pegase` = PEGASE 2869, and `ACTIVSg2000` / `case_ACTIVSg2000` = ACTIVSg2000. `lam` is the loading factor λ, and `eps` is ε.

Units: flows are in p.u. on a 100 MVA base, and voltages in p.u.

| File(s) | Produced by | Contents |
|---|---|---|
| `results_<case>.json` | `paper1_linear_bounding_sets/study/run_all.py, run_rest.py, merge2869.py` | DC thermal study per system. Keys: structure (buses, branches, E, pairs, island_pairs, bridges), budget_max_err (Theorem 2 identity), strong_counts[eps] (strong pairs and the Theorem 2 count), runs[] (one per loading lam and eps: criteria, immune_elements, searched, violated, evals_weak, evals_strong, n_strong, S_search, and where brute force ran: bf_violated, viol_pairs, nonisland_pairs, bf_flow_evals, t_brute, S_min, max_ties, mismatches), per_criterion[] = [m, sigma, n_weak, n_strong, work bound (-1 if not finite), mu, rho] at lam=0.8, eps=0.02, resid_sample[] = [\|c\|, \|interaction\|/(xi(\|Sk\|+\|Sj\|))]. |
| `resid_l2_<case>.json` | `paper1_linear_bounding_sets/study/resid_l2.py` | Random triples for Fig. 2: x = \|c_kj\|, y = \|interaction\| / (xi_m \|\|(S_k,S_j)\|\|), max_ratio = max y / bound. |
| `work_<case>_0.1.json` | `paper1_linear_bounding_sets/study/workbound.py` | Per criterion at eps = 0.1: [m, sigma, n_weak, n_strong, Prop. 2 bound, mu, rho, pre-search count]. |
| `table_numbers.json` | `paper1_linear_bounding_sets/study/make_tables2.py` | Numbers quoted in the thermal text (evaluations, reductions, times). |
| `kt_<case>.json, kt_compare.json` | `paper1_linear_bounding_sets/study/kt_filter.py, kt_compare.py` | Reimplemented Kaplunovich-Turitsyn filter and the comparison (Sec. VIII-D). |
| `native_ACTIVSg200.json, native_ACTIVSg2000.json` | `paper1_linear_bounding_sets/study/native_study.py` | Native RATE_A runs (Sec. VIII-E). |
| `multicase_<case>.json` | `paper1_linear_bounding_sets/study/multicase.py` | Envelope over four study cases: per-case S*, sum_S, S_envelope (Sec. VIII-E). |
| `struct_ACTIVSg2000.json` | `paper1_linear_bounding_sets/study/struct2000.py` | Coupling structure and Theorem 2 counts for ACTIVSg2000. |
| `cap_<case>.json` | `paper1_linear_bounding_sets/study/search_cap.py, cmp_cap.py` | Negative result: adding the filter's first-contingency cap (<1% change). |
| `redispatch_<lam>[_shed].json` | `paper1_linear_bounding_sets/study/redispatch.py` | Adjustment between contingencies, IEEE 118 (Sec. VI, VIII-F). results[] per first contingency k: status (pass / secured / fail), rows, iters, witness_j, witness_rows. |
| `eres_<case>_ch.json / _ser.json` | `paper1_linear_bounding_sets/study/esearch.py` | Energy model per system (ch = charging removed with the line, ser = series only): A_min_eig, cosine statistics, brute force (violated, S_min, bf_evals, violating_pairs), bound check (bound_violations, bound_max_ratio) and search[] per eps (evals, pair_solves, reduction, mismatches). |
| `etable_summary.json` | `paper1_linear_bounding_sets/study/make_etable.py` | Rows of Table II. |
| `estudy_118.json` | `paper1_linear_bounding_sets/study/estudy.py` | IEEE 118: energy model structure, bound validity, AC fidelity vs rev3 linearization (Gamma statistics). |
| `ethermal_118.json` | `paper1_linear_bounding_sets/study/ethermal.py` | IEEE 118: thermal criteria in the energy model vs AC and DC. |
| `coll2000.json` | `paper1_linear_bounding_sets/study/coll2000.py` | ACTIVSg2000 pairs flagged by the inertia test: [k, j, buses..., c, AC converged]. |
| `remainder_check_118.json` | `paper1_linear_bounding_sets/study/remainder_check.py` | AC minus energy-model voltage error vs a priori indicators (Discussion). |
| `vres_<TAG>_linearized.json` | `paper1_linear_bounding_sets/study/vsearch.py` | Power-mismatch linearization voltage study (rev3). |
| `vres_dec_<case>.json` | `paper1_linear_bounding_sets/study/vdec.py` | Decoupled B'' voltage study (rev3). |
| `vtable_summary.json, vcompare.json, vdiag.json` | `paper1_linear_bounding_sets/study/make_vtables.py, vcompare.py, vdiag.py` | Rev3 voltage table numbers, linear-model accuracy, B'' shunt diagnostic. |
| `vac2.json` | `paper1_linear_bounding_sets/study/vac2.py` | AC voltage minimum sets vs the two rev3 linear models (Table III rows). |
| `ac_summary_<lam>.json` | `paper1_linear_bounding_sets/study/ac_study.py, ac_analyze.py` | Per-pair Newton-Kantorovich guarantees on all IEEE 118 pairs. |
| `ac_refine_<lam>.json` | `paper1_linear_bounding_sets/study/ac_refine.py` | AC minimum sets from the guarantees alone. |
| `ac_classic.json` | `paper1_linear_bounding_sets/study/ac_classic.py` | Classical max-norm Kantorovich test (vacuous: median h = 52). |
| `ac_n1.json` | `paper1_linear_bounding_sets/study/ac_n1.py` | AC N-1 maxima and base voltages; R = AC MVA ratings. |
| `ac_loads_<lam>.npz` | `paper1_linear_bounding_sets/study/ac_loads.py` | AC solution of every pair: S (pairs x branches, MVA p.u.), Vm (pairs x buses), K, J (pair indices). |
| `ac_dcguided.json` | `paper1_linear_bounding_sets/study/ac_dcguided.py` | Rank of the AC worst pair in the DC ordering (60/67, 109/136). |
| `logs/` | `all of the above` | Run logs. |
| `superseded/` | `paper1_linear_bounding_sets/study/superseded/` | Outputs replaced in rev3 (tie sets truncated at 50, relative voltage limits). |

## Two counting units

- **Thermal.** `bf_flow_evals` = non-islanding pairs × branches. One evaluation of eq. (3) gives the flow on one branch for both directions.
- **Voltage.** The paper's brute-force unit is pairs × PQ buses (`etable_summary.json`, `nchk`). The raw `bf_evals` in `eres_*.json` counts pairs × criteria, and each PQ bus has up to two criteria (low and high), so it is up to twice as large.
- **Search.** Search evaluations are counted per criterion and direction, so the reported reductions are conservative for the search.
