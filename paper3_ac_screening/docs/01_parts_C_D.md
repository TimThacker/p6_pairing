# 01 · Parts C and D: the AC equations, and AC N-1-1 with redispatch

This guide covers the nonlinear gap that manuscript v8 leaves open: **no AC formulation**, since every bound sits on a linearization. The two linear gaps (non-branch elements, adjustment) are in [the Parts A and B guide](../../paper2_beyond_branches/docs/01_parts_A_B.md).

The mathematics, the decisions and every measured number are in [`paper3_ac_screening/notes/part_c_ac_formulation.md`](../../paper3_ac_screening/notes/part_c_ac_formulation.md). This guide is the map: what each piece is, why it is true, where its code, scripts, data and notebook are, and how robust it proved across the test systems.

## The one idea

**Split the model into a network part that is exactly linear and changes by low-rank terms under outage, and an injection part that is bus-local.**
- In DC the injection part is constant.
- Under adjustment it is affine in the controls.
- In AC, written in current-injection or polar edge form, it is the only place the nonlinearity lives.

So the paper's outage algebra (Woodbury pair formulas, couplings, separable bounds) carries over unchanged, and only the bus-local part needs new estimates.

## Part C: the AC equations

### C.1–C.3, C.5: current-injection form and the tiers

In current-injection form $I=YV$ is linear and a branch outage removes an exact rank-≤4 term. The constant-power currents and PV magnitudes are bus-local. A screening test proves that the pair's AC equations have exactly one solution in an explicit box (Banach's theorem in a weighted max-norm for a chord map).

| Tier | Reference point of the chord matrix | Cost |
|---|---|---|
| C2′ | the base point, with the pair's branch terms removed | Woodbury only |
| C2″ | refreshed at ≤ 64 buses where the iterate moved | low-rank Woodbury |
| post-$k$ | the AC solution after outage $k$ alone | one factorization per element |
| Newton | the pair's own Newton iterate | one factorization per pair |

Code: `cim.CIM.enclose_tiers` (and the single tiers). Notebook: [14](../../paper3_ac_screening/notebooks/14_ac_current_injection_tiers.ipynb).

### C.6, C.6′: polar edge coordinates (Theorem C3)

In polar form a branch's power depends only on $(\vartheta_f-\vartheta_t,v_f,v_t)$. The remainder of a pair therefore depends only on the **edge coordinates** $y=E\delta$, and a rigid rotation of an area (which defeats any rectangular bound) costs nothing. C3 screens a pair from its linear prediction alone.

**C.6′ (new in this round).** On ACTIVSg200, C3 enclosed only 49 of 173 single outages, although its deviations are smaller than IEEE 118's. The cause is the reactive losses $\approx|b|(v_f-v_t)^2$. In terminal coordinates their absolute-value majorant is $\approx|b|(h_f^2+|h_fh_t|)$, which loses the cancellation when both magnitudes move together. Adding $d_b=v_f-v_t$ as an edge coordinate gives $S_f=A(\vartheta)v_f^2+B(\vartheta)v_fd$ with a small $A$. Both majorants are valid, and C3 takes the smaller per branch (Proposition C3′). Single-outage coverage on ACTIVSg200 went from 28% to 75%, and pair coverage on IEEE 118 from 84.3% to 92.1%.

Code: `polar.Polar.enclose` (`forms=` selects the majorants). Notebook: [15](../../paper3_ac_screening/notebooks/15_polar_edge_and_apriori.ipynb).

### C.7: the a priori layer (Theorem C4)

A pair is screened out from per-element fixed points, exposure vectors and pair scalars, so the pair matrix is never formed:
- a convex cap-box majorant;
- the super-solution lemma;
- exact low-rank bounds for how a pair differs from its two single outages.

It costs one dense single inverse per element and $O(1)$ per pair, so it fits the search heap of Algorithm 1. This round also fixed the Lemma's strictness: a Picard limit is not a strict super-solution, so it is now inflated along a Perron vector and checked. Code: `apriori.APriori`. Notebook: [15](../../paper3_ac_screening/notebooks/15_polar_edge_and_apriori.ipynb).

### C.8: rounding, proved and predicted

The first AC round absorbed floating-point rounding in a safety margin. Now every computed quantity is replaced by a bound on its exact counterpart, against a model defined by the stored doubles:
- **Lemma R1.** An approximate inverse with defect $\varepsilon$ encloses the true inverse within a rank-one term $\frac{\varepsilon}{1-\varepsilon}\mathbf 1\hat z^\top$.
- **Lemma R2.** The defect passes exactly through any Woodbury update (pair, refresh, post-$k$). A pair's proved defect therefore costs a few matrix–vector products, not an $n^3$ residual.
- **Theorem C5.** C2′, C2″, C3 and C4 hold for the exact model with these replacements. `rigorous=True` is the default in `Polar`, `CIM` and `APriori`.

**The margin law (M1–M4).** How large must the margin be, and does it change between systems? Yes, predictably:
- **(M1) Base defect.** $\varepsilon_0=(1.06\text{–}1.30)\,\gamma_{d+16}\,\mathrm{cond}_{\rm abs}(J)$ on all four systems and every loading swept. Here $\mathrm{cond}_{\rm abs}=\||J^{-1}|J_{\rm abs}\|$ is Skeel's condition number with respect to the absolute terms $|V||Y||V|$ of the Jacobian, and $d$ is the degree of the busiest bus. It grows 270× from IEEE 118 to PEGASE 2869 and barely moves with loading. The ordinary $\mathrm{cond}(J)$ does not predict it: the ratio drifts from 290 to 540.
- **(M2) Pair defect.** $\varepsilon_p\le\varepsilon_0(1+\||XPV^\top|\|)$, measured at 0.55–0.94 of that.
- **(M3) Effect on C3.** The C3 radius moves by about the rounding forcing over $1-s$: from $3\times10^{-8}$ relative (IEEE 118) to $3\times10^{-5}$ (PEGASE 2869). A screened-out pair would be lost only near $u\,\mathrm{cond}_{\rm abs}\approx10^{-6}$, about $10^4$ times PEGASE 2869's conditioning.
- **(M4) Floor of the chord tests.** The CIM chord enclosures sit on an evaluation floor $\||Z|\Delta\Phi\|/(1-s)$, which scales with $\max|Y||V|$. The rigorous radius is the float radius plus about that floor. It is $10^{-10}$ p.u. on the small systems and $10^{-8}$ on PEGASE 1354, 70–180 times what the float-only test claims.

Two cases show why the margin must be proved rather than assumed:
- **A false exclusion.** On ACTIVSg200, pairs that island a bus have a singular Jacobian. The polar coupling misses this under rounding, and the float-only test *screened out* such pairs; the rigorous one rejects them.
- **A tolerance that did not transfer.** The fixed Newton tolerances of the post-$k$ and Newton tiers ($10^{-13}$, $10^{-12}$) are below PEGASE's evaluation floor ($4\times10^{-12}$), so those tiers silently never ran there. The tolerance is now tied to the M4 floor, after which every sampled PEGASE pair with an AC solution was enclosed.

Code: `p6bound.nonlinear.rounding`. Notebook: [16](../../paper3_ac_screening/notebooks/16_rounding_and_margin_law.ipynb).

## Cross-system results (Part C, λ = 1.0)

Samples, containment and timings are in the plan's Sec. 4.5. Notebook: [17](../../paper3_ac_screening/notebooks/17_cross_system_robustness.ipynb).

| System | Pairs | C3 enclosed | C4 screened out | Tiers enclosed | Containment violations | Proved $\varepsilon_0$ | C3 radius change from rounding (median) |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 15,502 (all) | 92.1% | 17.7% | 15501/15502 (all 15501 with an AC solution) | 0 | 2.8e-11 | 3e-08 |
| ACTIVSg200 | 14,723 (all) | 60.9% | 0.1% | 2998/3000 (all 2998 with an AC solution) | 0 | 1.0e-10 | 4e-07 |
| PEGASE 1354 | 800 (600 random + 200 stressed) | 66.8% (random 89%) | 4.1% | 277/300 (all 277 with an AC solution) | 0 | 1.5e-09 | 5e-06 |
| PEGASE 2869 | 200 (150 random + 50 stressed) | 70.0% (random 93%) | 5.1% | 40/40 (all 40 with an AC solution) | 0 | 7.6e-09 | 3e-05 |

How to read the table:
- **Pair sets differ by column.** C4 runs on all pairs among a sample of elements (150 on PEGASE 1354, 40 on PEGASE 2869). The tiers run on a subsample (all pairs on IEEE 118, 3,000 on ACTIVSg200, 300 and 40 on PEGASE).
- **"All with an AC solution"** means every pair of the tier sample that has an AC solution was enclosed, and none without one.
- **Stressed pairs** are the pairs with the largest linear voltage change. C3 encloses none of them on PEGASE, because it starts from the linear prediction; the tiers enclose them.
- **What decides coverage.** C3's failures are predicted by single-outage failures (93–100% of the pairs C3 fails on contain one). C4's coverage is predicted by the distribution of outage contraction factors: only elements with a factor below about 0.1 (IEEE 118) or 0.04 (ACTIVSg200) are self-screening.

## Part D: AC N-1-1 with redispatch

Theory and full results: `paper3_ac_screening/notes/part_d_ac_adjustment.md` (D.1–D.6). Paper: Section "AC N-1-1 With Redispatch".

Each first contingency k gets one of four outcomes:

- **secure** (`pass0` with no adjustment, `pass_rd` with one): a real-power adjustment u, and a proof (Theorem D1, built on C5) that the post-k state and every post-(k, j) AC state at u lie within all limits;
- **insecure** (`fail`): a Farkas infeasibility proof with a rigorous rounding bound on a convex relaxation (Jabr SOC plus current and clique cuts, Theorems D2–D3), showing that no adjustment in the ramp box works, with a witness of a few scenarios (Theorem D4);
- **undecided, likely insecure**: neither proof. The record keeps the best control found, its worst violation (`upper`, reproducible in pandapower) and the relaxation bound (`lower`).

Algorithm D2 runs the SLP, then the relaxation, then a multistart minimax search (D.4c). Deletion filters minimize the witnesses on both sides (D.4b). A conic oracle (Clarabel) picks the cut directions. When it fails numerically it retries with more regularization, and `psd_rel`/`psd_max` cap the clique cuts taken from an unconverged dual. Every direction gives a valid cut, so neither setting can make a proof wrong.

| System (λ = 1.0, 10% ramp) | First contingencies | Secure, u = 0 | Secure, redispatch | Insecure | Undecided | Bounding-set pairs | DC calls proved-insecure secure |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 177 | 29 | 62 | 67 | 19 | 67 + 113 = 180 | 28 of 67 |
| ACTIVSg200 | 173 | 21 | 11 | 109 | 32 | 114 + 14 = 128 | 11 of 109 |

pandapower re-solved every secure scenario at the proven-secure control (16,016 solves on IEEE 118, 5,482 on ACTIVSg200). All converged inside the limits, and every undecided violation was reproduced within 1e-9. Every witness on both systems is confirmed irreducible. On ACTIVSg200 that took reruns with budgets of 2 to 4 h. In 3 of the 32 undecided cases on ACTIVSg200 the last LP round hit its time limit, but every round that finished was feasible.

## Map: piece → code → script → data → notebook

| Piece | Code | Scripts (`paper3_ac_screening/scripts/`) | Data (`paper3_ac_screening/results/`) | Notebook |
|---|---|---|---|---|
| CIM, C1–C2″, tiers | `cim` | `c1_cim`–`c8_tiers` | `chord_*`, `refresh_*`, `post_*`, `tiers_*` | 14 |
| C3, C3′ | `polar` | `c9_polar`, `c11_systems` | `polar_*`, `systems_*` | 15 |
| C4 | `apriori` | `c10_apriori`, `c11_systems` | `apriori_*`, `systems_*` | 15 |
| C5, margin law | `rounding` | `c11_systems`, `c12_margin` | `systems_*`, `margin_*` | 16 |
| D1–D4, Algorithm D2 | `acadjust` | `d1_ac_adjust`, `d2_verify`, `d3_state_probe`, `d4_secure_witness`, `d5_minimax` | `d1_*`, `d2_*`, `d4_*`, `d5_*` | — |
| Summary | — | — | all of the above | 17 |

Rerun everything with, for example, `uv run python paper3_ac_screening/scripts/c11_systems.py case1354pegase 1.0 n_rand=600 n_hard=200`. The scripts' docstrings list their options. Logs of the cross-system runs are in `paper3_ac_screening/results/logs/`.

## What was open when this guide was written (Nov. 6), and where it went

- **The search.** The a priori layer (C4) was not yet wired into Algorithm 1's weak heap. *Done in Part F:* the AC-exact minimum set is computed and equals brute force ([02](02_ac_exact_search.md)).
- **C4 coverage.** C4 covered far fewer pairs than C3 (Sec. 4.5); the losses were the convex split, the fixed cap box and the dense $G_0$. *Addressed in F.7–F.13*: per-pair gain, per-element boxes, shaped profiles, the exact expansion, the componentwise test, and the direct pair test ([02](02_ac_exact_search.md#part-f-the-a-priori-test-step-by-step)).
- **Systems.** ACTIVSg2000 needs the MATPOWER file and was not run for the extensions. PEGASE results are samples.
- **Part B wall time:** see [the Parts A and B guide](../../paper2_beyond_branches/docs/01_parts_A_B.md).
- **Part D undecided cases.** 19 on IEEE 118 and 32 on ACTIVSg200. In all of them the convex relaxation is feasible (the D.3a limit). Real-power controls only; no taps, or shunt and DC-pole outages. *Reactive limits* were added later for Part F (G.9, F.14), not yet for Part D.
