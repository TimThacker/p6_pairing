# 02 · The AC-exact bounding set (Part F) and its generality (Part G)

Part F runs the paper's best-first search (Algorithm 1) with AC voltage criteria, and returns the exact AC minimum bounding set. Part G asks whether the a priori screening test behind it is general, and what generator reactive limits change. Proofs and the full record are in [`part_f_ac_exact_search.md`](../../paper3_ac_screening/notes/part_f_ac_exact_search.md) (F.1–F.17), [`part_h_wallclock_sections.md`](../../paper3_ac_screening/notes/part_h_wallclock_sections.md) (H.1–H.4) and [`part_g_nonlinearity_index.md`](../../paper3_ac_screening/notes/part_g_nonlinearity_index.md) (G.1–G.10).

## Part F: the search

**Criteria.** For every PQ bus `i` and direction `s = ±1`: is `s·|V_i|` above its limit after some N-1-1 pair? If it is, which pairs attain the worst value? The limits are the N-1-calibrated band of Part D (`acadjust.ac_vband`). The minimum bounding set `S_min` is the minimum hitting set of the worst-pair tie sets (`hitting`).

**How the search stays exact** (`acsearch.ACVoltageSearch`):
1. **Uncapped pairs.** Pairs that the a priori test does not screen out are evaluated first. An *evaluation* is a rigorous AC enclosure (`cim.CIM.enclose_tiers`: chord, refresh, post-k, Newton tiers), and gives a guaranteed `|V|` interval.
2. **Capped pairs.** A screened-out pair gets a **key**, an upper bound on `s·|V_i|` per criterion: the linear prediction, plus the cross-term enclosure, plus the guaranteed remainder bound. Keys are popped in decreasing order.
3. **Weak stream.** Pairs screened out by the separable F1 test with small `θ` are not keyed one by one. A separable score bounds them per element, as in the paper's weak heap.
4. **Stopping.** A criterion is decided when no unevaluated key can exceed the best evaluated value or the limit. Pairs without a rigorously enclosed AC solution are *flagged*: reported as set members and kept out of the per-criterion decisions.

Exactness follows from the keys being valid upper bounds: every pair that could matter is evaluated. The saving equals the share of pairs the a priori test screens out.

**Exactness test (F-T1)** against brute-force AC over every non-islanding pair (`paper3_ac_screening/scripts/f0_acref.py`, `f1_acsearch.py`):

| case | λ | violated | `S_min` | mismatches | flagged = no AC solution | pairs evaluated |
|---|---|---|---|---|---|---|
| IEEE 118 | 1.0 | 22 / 22 | 18 / 18 | 0 | (57, 63) | 3,662 / 15,502 (23.6%) |
| IEEE 118 | 0.8 | 12 / 12 | 7 / 7 | 0 | none | 3,139 / 15,502 (20.2%) |
| ACTIVSg200 | 1.0 | 110 / 110 | 25 / 25 | 0 | the 6 without a solution | 8,366 / 14,723 (56.8%) |
| IEEE 118, **reactive limits** | 1.0 | 43 / 43 | 25 / 25 | 0 | the 3 without a solution | 11,377 / 15,502 (73.4%) |
| IEEE 118, **reactive limits** | 0.8 | 28 / 28 | 15 / 15 | 0 | none | 11,023 / 15,502 (71.1%) |

Source: `paper3_ac_screening/results/f1_<case>_<lam>[...].json`. The ACTIVSg200 rows use the difference form (C.6′) for every test.

## Part F: the a priori test, step by step

The saving is the a priori coverage, so most of Part F is about making Theorem C4 (C.7) cover more pairs. Each step is a proposition in the note, and each kept soundness: the bounds were checked against Newton every time.

| Step | Idea (statement) | IEEE 118 | ACTIVSg200 | Note |
|---|---|---|---|---|
| C4 | singles' fixed points + low-rank pair corrections, convex split | 17.7% / 22.5% (λ 0.8 / 1.0) | ≤ 0.55% | F.5–F.6 |
| F1 | per-pair second-order gain instead of the element bound | 26.9% / 34.1% | — | F.7 |
| per-element boxes, difference form | each element's own cap box; `d_b = v_f − v_t` coordinates | — | 0.17% → 1.0% | F.8 |
| F2, F3 | shaped interaction profile `d ≥ ζ_k + ζ_j`; Cauchy–Schwarz split | 39.7% (λ 1.0) | 3.8% | F.9 |
| F4 | exact expansion (α = 1, no PSD shift) | 48.7% | 12.1% | F.11 |
| F5, F6 | componentwise test; Neumann profile | 65.4% | 19.6% | F.12 |
| F7 | direct pair test: the Lemma on the pair itself, with a rank-8 Woodbury bound | 82.0%* | 44.6%* | F.13 |
| **F8** | **dense direct test:** the pair's signed Woodbury matrix and linear step, with rigorous error terms | 86.9%* | 57.8%* | F.16 |

\*Sampled pairs (150 elements, up to 4,000 pairs) at nominal load, from the generality sweep (`g6_soundness.py`); the earlier rows are over all pairs.

What the ceiling is, and what binds (F.13, `paper3_ac_screening/scripts/g8_slack.py`):
- **The ceiling.** Theorem C3 on the pair's own Jacobian is the ceiling for any pair test of this family: 41% on IEEE 39 and about 59% on ACTIVSg200.
- **What C4 lost.** C4's split into singles plus an interaction profile cost most of the gap. Applying the Lemma to the pair directly removes the split.
- **The Woodbury correction.** The Cauchy–Schwarz bound `ζ η^T` is replaced by the exact 8 × 8 normalized inverse between nonnegative factors (Proposition F7).
- **Cancellation and the linear step (F.16).** The dense test forms the pair's signed matrix and linear step, and bounds their error rigorously (Proposition F8). On IEEE 39 this takes the test from 13.9% to 30.2%, against 30.8% with the exact matrix and step.
- **What remains** is the `Rhat` majorant against C3's own remainder: 30.2% against 40.7% on IEEE 39. On ACTIVSg200 the test is at 57.8% against about 59%.

Part F with each test (IEEE 118, λ 1.0, pairs evaluated): 37.1% (F.12) → 23.6% (F.13) → 17.2% (F.16). On ACTIVSg200: 87.9% (F.11) → 80.4% (F.12) → 56.8% (F.13) → 43.0% (F.16). Still exact in every run.

## Part G: generality and generator reactive limits

- **The PEGASE grid (G.11).** With the current test (difference form, per-element boxes, dense direct test alone) on 150 sampled elements and 4,000 pairs per cell, 7 cells each: PEGASE 1354 screens out 79.5–91.8% of pairs (86.7% at λ 1.0) and PEGASE 2869 74.5–89.2% (81.0%), with 0 violations in 2,100 Newton checks. The F.8 box study of PEGASE 2869 now has its difference-form row (22 of 40 self-screening, against 11 with the global box).

### G.1–G.7: the outage contraction factor

- *Prior work.* A literature survey found no proven, outage-indexed measure of nonlinearity (`notes/literature/nonlinearity_index.md`).
- *The factor.* The outage contraction factor `s_o` (the contraction factor of C3 for outage `o`) needs no AC solve. It tracks the realized nonlinearity outage by outage (Spearman 0.83–0.87), and across 7 operating points on each of four networks (0.86–1.00). It also tracks the screened-out share of pairs (−0.93).
- *The DC–AC gap is not nonlinearity.* Its correlation with realized nonlinearity changes sign between networks.

### G.10: the factor does not depend on units

**Proposition G2.** Under positive diagonal rescaling of edge coordinates, state and equations (units, per-unit bases), `L = |E J_o^-1| N(t)` maps to `D L D^-1`, so `s_o = rho(L)` is unchanged. This answers Dobson's objection for every change of units. Non-diagonal or nonlinear changes of coordinates are not covered: the terminal and difference forms give different `s_o` (ratio p10 0.69, p90 1.86).
- Checks on IEEE 118 (`g11_invariance.py`): the power base 100 → 1000 MVA moves `s_o` by at most 1.3e-10 relative.
- Random diagonal rescaling of a formed `L` leaves its Perron root unchanged to 3e-15.
- Proof: [`part_g_nonlinearity_index.md`](../../paper3_ac_screening/notes/part_g_nonlinearity_index.md) G.10.

### G.8: is the screening test general?

The test's parameters were frozen on IEEE 118 and ACTIVSg200, then run on six held-out networks (IEEE 30, 39, 57, 300, RTS-24, PEGASE 89) plus the two in-sample ones. Each network ran in seven cells: load 0.8 / 1.0 / 1.1 / 1.2, voltage setpoints −0.02, reactive load ×1.5, and a shifted dispatch. Every sampled screened-out pair was checked against Newton.

Three properties, kept apart:
- **Soundness** (bounds hold) is a theorem within the model.
- **Exactness** of the bounding set follows from soundness.
- **Coverage** depends on the network, and is not expected to transfer.

| Network (nominal load) | Coverage, F.12 → F7 → F8 | Newton checks (F8) | Violations | Worst bound ratio |
|---|---|---|---|---|
| RTS-24 | 22.0% → 44.6% → **65.7%** | 1,050 | 0 | 0.90 |
| IEEE 30 | 17.6% → 51.0% → **77.4%** | 1,050 | 0 | 0.87 |
| IEEE 39 | 3.0% → 13.9% → **30.2%** | 902 | 0 | 0.82 |
| IEEE 57 | 2.0% → 10.1% → **17.7%** | 1,050 | 0 | 0.92 |
| PEGASE 89 | 48.8% → 59.9% → **67.5%** | 1,050 | 0 | 0.93 |
| IEEE 300 (6 of 7 cells) | 16.8% → 28.3% → **37.6%** | 900 | 0 | 0.94 |
| IEEE 118 (in sample) | 66.4% → 82.0% → **86.9%** | 1,050 | 0 | 0.99 |
| ACTIVSg200 (in sample) | 18.8% → 44.6% → **57.8%** | 1,050 | 0 | 0.84 |

With F8: 0 violations in 8,102 Newton checks (the F7 sweep: 0 in 7,679).

Larger networks (terminal form, before F7) are also sound. PEGASE 1354 has 0 violations in all 7 cells, with 37% / 28% / 19% coverage at λ 0.8 / 1.0 / 1.2 (33.4% at λ 1.0 with the dense test, F.17). RTE 1888 covers 1.3% / 0.7% at λ 0.8 / 1.0.

**ACTIVSg2000** (F.17; 150 sampled elements, 1,000 pairs, difference form, frozen parameters): 82.4% / 77.3% / 68.9% / 63.3% screened out at λ 0.8 / 1.0 / 1.1 / 1.2, 74.6% and 72.4% in the voltage-setpoint and reactive-load cells (the shifted-dispatch base does not solve). 0 violations in 600 Newton checks, worst ratio 0.91, about 18 min of screening per cell.

Findings:
1. **Coverage falls with loading** on every network.
2. **It reflects real nonlinearity, not tuning.** On IEEE 39 and 57, enlarging the cap box changed nothing.
3. **One over-fit was found and fixed.** The terminal form, picked on IEEE 118, was worse on 6 of 8 networks. Both forms are now the default (`ACVoltageSearch.APRIORI`).

### G.9: generator reactive limits

Everything above uses the fixed-PV model. With limits (`qlim.newton_qlim`: PV → PQ at the violated limit, back to PV when the voltage crosses the setpoint):

| | Result (`g9_qlim.py`; 9 networks) |
|---|---|
| Fixed-PV base | Already violates the limits on 7 of 9 networks |
| Pairs that switch a further generator, from a limited base | 44–98% (IEEE 30: none) |
| PQ voltage error of the fixed-type model | Up to 0.05–0.13 p.u.; above 0.01 p.u. in 5–25% of pairs |
| Data caveat | pandapower's ACTIVSg200 limits contradict its own base (28 of 37 PV buses); under limits it is not a sensible base |

**Proposition G1 (Q-consistency).** A screened-out pair's fixed-type solution solves the limited model when two things hold:
- every PV bus's reactive injection interval lies within its range. The interval comes from the branch-flow Taylor expansion with interval Hessians on the pair's enclosure box;
- every held bus stays on the right side of its setpoint.

`qlim.QCheck` implements it. On IEEE 118 it accepted 28% of pairs. In 150 Newton checks of screened-out pairs there were 0 Q-enclosure violations, and no pair that passed the check switched under `newton_qlim`.

**Part F with limits (F.14).**
- *Limited base.* The base is re-solved with limits (`ACCase(qlim=True)`).
- *Keys.* Only Q-consistent pairs keep a key.
- *Evaluation.* Every evaluation is `qlim.evaluate_limited`: Newton with switching, then a polar model built at the switched solution, then C3 at its base, then the consistency check.
- *Exact.* See the table at the top.
- *Limits change the bounding set.* At λ 1.0, 21 more criteria are violated, all undervoltage. The fixed-PV minimum set contains a worst pair for only 14 of the 43 criteria.

**Keys for pairs whose generators switch (F.15).**
- *Directional Q check* (`QCheck.directional`). It bounds `|h^p_i E J_p^-1| Rhat` instead of `|h_i|` times the edge remainder, which keeps the cancellation among the branch flows at a generator bus. The Q intervals are 24% narrower, and the Q-consistent pairs go from 4,163 to 4,489.
- *Switched base models* (`screen_switched`). Pairs are grouped by predicted switch set. For each set, the direct test runs on the base with those generators held at their limits, followed by the consistency check. 693 pairs get their voltage intervals without Newton.
- *Result on IEEE 118, λ 1.0.* Still exact (43 / 43 criteria, `S_min` 25 / 25). Pairs evaluated go from 11,377 (73.4%) to 10,359 (66.8%).
- *What is left.* 3,813 of the remaining evaluations are pairs that fail the direct test with or without limits, and most of the rest are pairs whose Q really is near a limit.

## Code, scripts and data

| Piece | Code | Scripts | Data (`data/`) |
|---|---|---|---|
| Search, F-T1 | `acsearch.ACVoltageSearch`, `brute_force_voltage` | `f0_acref`, `f1_acsearch` | `ac_ref_*.npz`, `f1_*.json` |
| Search over sections (H.11) | `ACVoltageSearch(elements=)`, `CIM(elements=)` (`model`, `outage`, `additive`), `zones.tapped_sections`, `zones.Sections` | `f0_acref zones=tapped`, `f1_acsearch zones=tapped` | `ac_ref_*_zones.npz`, `f1_*_zones.json` |
| A priori test (C4, F1–F8) | `apriori.APriori` (`pair_theta`, `pair`, `pair_direct`, `certify`; `dense=True` for F8) | `c10_apriori`, `g2_boxes`, `g4_shaped`, `g5_pairdiag`, `g7_panel`, `g8_slack` | `apriori_*`, `g2_*`, `g4_*`, `g5_*`, `g7_*`, `g8_*` |
| Outage contraction factor | `polar`, `apriori` | `g1_index`, `g1_light_sample`, `g1_relate`, `g3_grid` | `g1_*`, `g3_*` |
| Generality sweep | — | `g6_soundness` (`direct=1`), `g6_soundness_lib`, `g6_summary` | `g6_soundness_*.json` (`_direct`: with F7; `_direct_dense`: with F8) |
| Reactive limits | `qlim` (`bus_qlim`, `newton_qlim`, `QCheck`, `QCheck.directional`, `evaluate_limited`, `switched_case`, `screen_switched`), `ac.ACCase(qlim=True)` | `g9_qlim`, `g10_qcheck`, `f0q_acref`, `f1_acsearch qlim=1` | `g9_qlim_*`, `g10_qcheck_*`, `ac_ref_qlim_*`, `f1_*_qlim.json`, `f1_*_qlim_f15.json` |

Tests (`paper3_ac_screening/tests/test_extensions_nonlinear.py`, `paper3_ac_screening/tests/test_acsearch.py`):
- `test_apriori_pair_gain`, `test_apriori_shaped_profile`, `test_apriori_exact_expansion`, `test_apriori_componentwise_neumann`, `test_apriori_direct_pair`, `test_apriori_direct_dense`;
- `test_qlim_switching`, `test_evaluate_limited_matches_switching_newton`, `test_qcheck_directional_and_switched_base`;
- `test_keys_bound_brute_force_ac`, `test_search_matches_brute_force_on_subset`;
- `test_cim_zones_exact_and_sound`, `test_search_matches_brute_force_on_sections`.

## Part H: wall clock and sections

- **Wall clock (H.1, superseded by H.9).** Per pair, the screen as it stood was slower than a sparse Newton solve on every network measured: about 1.3× its saving on IEEE 118 at light load, about 15× on PEGASE 1354 and about 60× on ACTIVSg2000. The diagnosis (H.5): about 34 operator applications per pair, each a memory-bound pass over dense matrices.
- **Faster than brute force (H.5–H.9, [07](06_screening_speed.md)).** Search changes (Picard tolerance, the inflation direction from the last Picard step, fewer box rounds), the same quantities evaluated more cheaply (block-wise `rhat`, six coefficients per symmetric block, batched box coefficients), and new rigorous bounds (exact cancellation on a local block, the Lemma R1 excess from the product with |M0|, a float32 product on rounded-up inputs, the linear step from per-element tables). End to end, screen plus Newton on the rest against Newton on everything, one core: IEEE 118 3.98× / 2.89× / 1.80× at λ 0.8 / 1.0 / 1.2, ACTIVSg200 1.35×, PEGASE 1354 1.02× projected; 0 unsafe exclusions in every run.
- **Closed-form box (H.2).** One scalar quadratic per row in place of the Picard iteration (`APriori(direct_solver="ray")`). Rigorous, but not faster, and it screens out fewer pairs. A local (clustered) operator was also tried and fails: the remainder is not localized.
- **Newton first, then the proof (H.3, `APriori.pair_post`).** The Lemma centred at a Newton solution, with the base-anchored pair operator and the derivative form of the majorant (`rhat_bil`). It needs no factorization at the solution. It proves 91–100% of pairs on IEEE 118, 44–86% on ACTIVSg200, 95–100% on PEGASE 1354 and 88% on ACTIVSg2000, always a superset of the a priori test. Its bars are at residual size. It costs 1.4–2 Newton solves per pair on the small networks, 4–9 on PEGASE and about 20 on ACTIVSg2000, always less than C3 (PEGASE: 74–352 ms against 0.9–1.9 s).
- **What did not help (H.2, H.6–H.8).** A shared box per family of pairs (`APriori.pair_family`: sound, same coverage, not cheaper), majorants of the dense product from element profiles or earlier iterates (sound, too loose or no reuse), and a norm-wise sparse proof (valid only near the solution).
- **Breaker-to-breaker sections (H.4, Proposition H1, `p6bound.common.sections`).** A two-terminal zone with zero-injection interior buses is exactly one two-port after Kron reduction. Section-level screening is sound against the sectioned network: 0 violations in 210 checks on IEEE 39 and 118, and the sectioned and equivalent solves agree to 1e-10. Screening model elements instead does more work, screens out less and mislabels same-zone pairs as islanding. Sections of any rank (H.10, `Polar(elements=)`): branches removed together, isolated buses' equations replaced so their load is lost; exact against the post-outage Jacobian and sound against Newton. By one data-free section rule (`p6bound.common.zones`, `h9_endtoend.py zones=tapped`), the end-to-end study by sections is 3.61× faster than brute force on IEEE 118 and 1.56× on ACTIVSg200, with 0 unsafe exclusions.
- **The bounding-set search over sections (H.11, N2.3).** The search's AC evaluations (the CIM enclosure tiers) take sections too (`CIM(elements=)`): isolated buses' equations are replaced, the remainder majorant is zero on them, and pairs that isolate a bus only together skip the low-rank tiers for the Newton tier. `ACVoltageSearch(elements=)` then runs Part F over section pairs. Against Newton on every section pair it is exact: IEEE 118, 18 / 18 violated criteria and minimum set 14 / 14 sections, 1,829 of 10,292 pairs evaluated; ACTIVSg200, 98 / 98 and 14 / 14, 5,752 of 17,740 evaluated; no mismatch. By branches the minimum sets are 18 and 25. On the Part F pipeline (scan tiers, CIM evaluations at 70–160 ms per pair) it was slower than brute force (225 s against 118 s on IEEE 118).
- **The search on the end-to-end pipeline (H.12, `ACVoltageSearch(pipeline="direct")`, the default).** Keys are the direct test's proved voltage intervals; the pairs the search must look at are solved by Newton (`evaluation="newton"`, brute force's standard) or by Newton and the post-solve proof with a CIM fallback (`evaluation="proof"`). One core, against Newton on every pair in the same process, with the same result as brute force: IEEE 118 3.36× (sections) and 3.12× (branches), ACTIVSg200 1.49× and 1.33×. With proofs: 2.41× and 0.69× by sections. `pipeline="partf"` keeps the Part F search.
- **Thermal criteria (H.13, `thermal=True`).** One criterion per branch, max-end MVA against the AC rating. A proved pair's flow key comes from the direct test's box on the branch's end magnitudes, their difference and its angle difference (`_flow_keys`; the difference coordinate keeps the cancellation y_ff ≈ −y_ft, which cut the key gap fivefold). Exact against brute force on all four studies (IEEE 118: 136 of 186 branches violated, thermal minimum set 60 by sections and 77 by branches; ACTIVSg200: 146 and 157 of 245, 56 and 62), no key below a Newton flow, and faster than brute force with voltages and flows together: 2.95× / 3.10× on IEEE 118, 1.65× / 1.12× on ACTIVSg200 (sections / branches).
- **P1 and P6 events from breaker topology (H.14, `p6bound.common.breakers`).** A synthetic node-breaker layout over any case: rings, breaker-and-a-half, breakerless taps and radial units, and shared line-transformer positions. A topology processor turns it into P1 elements (each the branch set its own fault removes: 37 of 131 on IEEE 118 remove 2–4 branches, 36 of 160 on ACTIVSg200 remove 2–11) and processes every P6 pair on the switching state. An additive pair (exactly the union of its two elements) is the zone outage of H.10, so the direct test keys it. Bus splits, isolated injections and pairs that lose an extra branch (1–2% of pairs) have no key and are always evaluated (`ACVoltageSearch(custom=)`). The search is exact against brute force on IEEE 39, IEEE 118 and ACTIVSg200, with voltage and thermal criteria together, and no key is below a Newton value: 3.14× on IEEE 118 and 1.10× on ACTIVSg200, one core. A bus split on ACTIVSg200 leaves a part at 0.912 p.u.; only the node-breaker model shows it.

