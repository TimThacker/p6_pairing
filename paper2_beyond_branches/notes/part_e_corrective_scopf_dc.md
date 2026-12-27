# Part E (DC): corrective security-constrained redispatch for P6

*This file holds the DC part of Part E (E.1–E.4 the problem and its exact DC solution, E.6 tests, E.7 first results, E.9 multi-element first stages). The AC sections (E.5, E.8, E.10) are in `part_e_corrective_scopf_ac.md`. The text is as written; it was split by model on 2026-11-30.*

Started 2026-11-23. This extends Parts B (adjustment in the linear model) and D (AC N-1-1 decided by proofs). Both of those find *an* adjustment that makes a first contingency secure. Neither matches the TPL-001 P6 sequence, which has three steps:
- the system rides through the first outage on emergency ratings;
- operators adjust, and flows return to normal ratings;
- the second outage hits at that adjusted dispatch. Emergency ratings apply again, and a second corrective action is allowed, including non-consequential load loss.

Part E states that sequence as an optimization. It solves the sequence exactly in DC (E.1–E.4). For AC (E.5), the plan is to bracket the optimal cost from above and below, giving a guaranteed optimality gap.

## E.1 Sets, data, controls

- First contingency `k ∈ C`, second `j ∈ C \ {k}`, non-islanding as in Parts A–D. Monitored branches `m`, with flow direction `s = ±1`.
- Base flows `f⁰ = λ f`. Injection sensitivities `H` (PTDF, slack reference). `H_g` and `H_L` are the columns at generator and load buses.
- Post-k: `f^k = f⁰ + D_{:k} f⁰_k` and `H^k = H + D_{:k} H_k`. Post-(k, j): `f^{kj}_m = f^k_m + d^{(k)}_{mj} f^k_j` and `H^{kj}_m = H^k_m + d^{(k)}_{mj} H^k_j`, with `d^{(k)}_{mj} = (D_{mj} + D_{mk} D_{kj}) / (1 − D_{kj} D_{jk})` (Part B).
- Ratings: normal `R^N` (the `R` of v8) and emergency `R^E = κ R^N`, with `κ ≥ 1`. Native RATE_A/RATE_B can replace both.
- First-stage control `u ∈ U = {lo ≤ u ≤ hi, 1ᵀu = 0}`, with `lo`, `hi` from the ramp fraction `r` (Part B).
- Second-stage control per second contingency `j`:
  - redispatch `v_j` with `pmin ≤ pg + u + v_j ≤ pmax` and `|v_j| ≤ r₂ pmax`;
  - load loss `σ_j ∈ [0, pd]`;
  - balance `1ᵀv_j + 1ᵀσ_j = 0` (shedding load raises net injection).

## E.2 The problem for one first contingency k

```
minimise    cᵀ(u⁺ + u⁻)  +  ρ Σ_j [ cᵀ(v_j⁺ + v_j⁻) + π 1ᵀσ_j ]
subject to  (I)   s f^k_m                                  ≤ R^E_m   ∀ m, s     (instant post-k; data check)
            (II)  s (f^k_m + H^k_{m,g} u)                  ≤ R^N_m   ∀ m, s     (post-k, adjusted)
            (III) s (f^{kj}_m + H^{kj}_{m,g} u)            ≤ R^E_m   ∀ m, j, s  (instant post-(k, j))
            (IV)  s (f^{kj}_m + H^{kj}_{m,g}(u + v_j) + H^{kj}_{m,L} σ_j) ≤ R^N_m   ∀ m, j, s
            u ∈ U,  (v_j, σ_j) ∈ V_j(u)
```

- **(I)** involves no control. If it fails, `k` is a P1 violation, and no corrective action can fix it in the P6 sense. With the v8 ratings, (I) holds by construction.
- **(III)** has no second-stage variables. It is the binding test of *whether* `u` survives the second outage.
- **(IV)** is where P6's second corrective action and load loss enter.
- **`ρ`** weighs the second stage against the first. `ρ → 0` gives the lexicographic reading: minimum first-stage cost, then minimum load loss. `ρ = 1/|C|` is the expected cost under uniform second contingencies.

**Reductions.**
- With `κ = 1`, no second stage and no load shed, the problem is exactly Part B's program (13), so its statuses and redispatch must reproduce Part B. This is test E-T1.
- With `κ = 1` and a second stage, (III) implies (IV) at `v_j = 0, σ_j = 0`, so the second stage is never used. A second stage only matters when `κ > 1`, which is the reason emergency ratings exist.

**Outcomes per k:**
- `secure_no_action` when `u = 0` is optimal and every `σ_j = 0`;
- `secure_redispatch`;
- `secure_with_load_loss` when some `σ_j > 0`, which P6 permits;
- `insecure` when (II) and (III) are infeasible over `U`. The proof is Part B's phase-1 value with a deletion-filtered witness.
- `p1_violation` when (I) fails.

## E.3 Solution by row and column generation (DC)

1. Start with no rows and no active second stages, at `u = 0`.
2. **Separation.** At the current `(u, v, σ)`:
   - find every violated row of (II) and (III) exactly, vectorized over all `(m, j)`;
   - for each *inactive* `j`, check (IV) at `v_j = σ_j = 0`, and activate `j` if it is violated;
   - for each *active* `j`, check (IV) at its current `(v_j, σ_j)`.
   - Add the most violated row per `(class, s)`, and per active `j`.
3. Re-solve the LP (HiGHS) over the active rows and the active second stages only.
4. Stop when separation finds nothing.

**Why it is exact.** An inactive `j` has `v_j = σ_j = 0` feasible at zero cost, and its (IV) rows are all satisfied at the final `u`. Adding its variables cannot lower the objective, because it is a sum of non-negative terms. So the final LP's optimum is the optimum of the full problem. LP duality then proves optimality: the duals of the active rows prove the DC optimum. This is test E-T2 against the LP with *all* rows and all second stages written out.

## E.4 What is new against Parts B and D

| | Part B | Part D | Part E |
|---|---|---|---|
| Objective | ‖u‖₁ (+ shed) | none (feasibility) | cost of u and of the second stage |
| Post-k state at u = 0 (emergency) | no | no | (I) |
| Emergency vs normal ratings | single R | single R | κ, or native ratings |
| Second corrective action, load loss after j | no | no | (IV), per-j recourse |
| Model | DC | AC (proofs) | DC exact (E.3); AC bracket (E.5) |

## E.6 Tests

- **E-T1:** `κ = 1`, no second stage, no shed. Status and ‖u‖₁ equal `Adjuster(...).run("enum")` for every first contingency of IEEE 118 at λ = 0.8 and 1.0.
- **E-T2:** row and column generation equals the fully written-out LP (all rows, all second stages) on sampled first contingencies.
- **E-T3:** Part E with `κ ≥ 1` and the second stage relaxes Part B: (III) loosens from `R^N` to `R^E`, and (IV) at `v_j = σ_j = 0` equals Part B's post-(k, j) row. So a first contingency Part B secures stays secure, at no greater cost, and the cost does not increase in `κ`.
  - Turning the second stage *off* removes (IV) entirely. That is a further relaxation, not "no recourse". "No recourse" is Part B with `R^E`.
- **E-T4:** if the scaled base dispatch is outside `[pmin, pmax]`, the first stage must restore it (`pg + u` within limits). Otherwise the zero second stage is infeasible, and the E.3 argument fails. This was found on IEEE 39 at λ = 1.1, with 6 units above `pmax`. Before the fix, 18 of 35 first contingencies came out cheaper than the full LP.

## E.7 First results (2026-11-23, DC)

All tests pass.
- **E-T1:** 0 mismatches against Part B on all 177 first contingencies of IEEE 118 at λ = 0.8 and at λ = 1.0.
- **E-T2:** 0 mismatches against the full LP on IEEE 30 / 39 / 57 at six loading and κ settings. The largest residual over all rows is ≤ 1.2e-14.

IEEE 118, λ = 1.0, ramp 10%, second-stage ramp 10%, ρ = 1e-3, π = 1000:

| κ | Insecure | Secure, no action | Secure, redispatch | Secure with load loss | Time |
|---|---|---|---|---|---|
| 1.0 | 68 | 44 | 65 | 0 | 5 s |
| 1.1 | 45 | 44 | 84 | 4 | 29 s |
| 1.2 | 33 | 44 | 85 | 15 | 4 s |
| 1.3 | 25 | 44 | 79 | 29 | 43 s |

Emergency ratings with the P6 second action halve the insecure count by κ = 1.2. The single-rating reading of Part B therefore overstates P6 insecurity on this case.

ACTIVSg200 (`case_illinois200`), λ = 1.0, same settings (`paper2_beyond_branches/results/e1_case_illinois200_1.0.json`). The largest residual is ≤ 1.7e-15:

| κ | Insecure | Secure, no action | Secure, redispatch | Secure with load loss | Time |
|---|---|---|---|---|---|
| 1.0 | 129 | 27 | 17 | 0 | 20 s |
| 1.1 | 100 | 27 | 26 | 20 | 26 s |
| 1.2 | 84 | 27 | 27 | 35 | 46 s |
| 1.3 | 76 | 27 | 27 | 43 | 39 s |

On ACTIVSg200 the second-stage load loss does most of the work: the redispatch-only count barely moves past κ = 1.1. The total cost over secure first contingencies rises with κ because more of them become secure; costs are comparable only per first contingency.

IEEE 118 data: `paper2_beyond_branches/results/e1_case118_1.0.json`.

ACTIVSg2000, λ = 1.0, same settings, every fifth first contingency (552 of 2,756; `paper2_beyond_branches/results/e1_case_ACTIVSg2000_1.0_step5.json`, run 2026-11-24). The largest residual is ≤ 4.1e-13:

| κ | Insecure | Secure, no action | Secure, redispatch | Secure with load loss | Time per first contingency |
|---|---|---|---|---|---|
| 1.0 | 360 | 145 | 47 | 0 | 0.45 s |
| 1.2 | 190 | 145 | 64 | 153 | 1.8 s |

- **Scaling fix.** The first attempt ran for 10 hours. A first contingency whose post-k flow exceeds R_N violates row (IV) in nearly every post-(k, j) state at u = 0, and the separation opened every one of those second stages at once (k = 180: 2,749 stages, 5.2 M LP columns, 276 s). New stages now open only when no other row is violated, at most `batch` per round, most violated first. Exactness is unchanged; k = 180 now takes 1.4 s and needs no second stage.
- **Reading.** Most insecure first contingencies are far from feasible. The phase-1 overload at κ = 1.0 has median 28 MW and maximum 975 MW over the rating; at κ = 1.2, median 25 MW. The v8 ratings are calibrated on N-1 flows only and the ramp is 10%, so large N-1-1 overloads are expected. I have not yet checked which second contingencies drive the largest ones, for example near-radial ones with large LODFs. That check is open.

**Open:**
- the wall time varies with the iteration count (batch size 5 rows per class);
- the AC bracket (E.5).

## E.9 Multi-element first stages (2026-11-23)

`CorrectiveSCOPF.first_set(branches, gens)` runs Part E for a first stage made of several branches and/or lost generators: P4 stuck-breaker events, P2 bus and breaker faults, and P3 generator losses.
- **Post-outage network:** the DC network is refactored without the branches, which is exact for any number of them. Lost output is picked up by the slack.
- **Second contingencies:** use the LODFs of the post-outage network.
- **Lost units:** a lost unit's redispatch is fixed at 0.
- **Islanding** first stages are reported as such.

Tests:
- `first_set([k])` equals the rank-one `first(k)` on 60 IEEE 118 and 10 IEEE 39 first contingencies.
- The two-branch and lost-generator post-outage flows equal a direct DC re-solve.

This is the bridge to Aim 2 (N2.3). Breaker-defined events from `ctgsuite.nodebreaker` go through the same corrective SC-OPF.

### E.9a Breaker-defined events on synthetic ring substations (2026-11-23)

Setup:
- the umbrella's `ctgsuite nodebreaker-run case118` turns every bus into a breaker ring, then generates P1, P2 (bus and internal breaker faults) and P4 (stuck breaker);
- each event runs through `first_set(..., sequence=False)`: emergency rating after the event, corrective redispatch to normal ratings;
- κ = 1.2, λ = 1.0.

| Ratings | P1 (239) | P2 (532) | P4 (865) |
|---|---|---|---|
| v8 (branch N-1 calibration) | 226 no action, 4 redispatch, 9 emergency violation | 452 / 25 / 47, 2 insecure | 717 / 48 / 90, 4 insecure |
| all P1 (branch *and* generator N-1; `ratings="all_p1"`) | **239 no action** | 487 / 16 / 20, 3 insecure | 781 / 32 / 40, 6 insecure |

With ratings calibrated on every P1 element, every P1 event is secure by construction, which is a sanity check. Even so, 78 of 865 P4 events (9%) need corrective redispatch, exceed emergency ratings, or cannot be restored. Single-element N-1 analysis does not see them. This is the case for Aim 2 in one table.

Caveats:
- The all-P1 rule raises a few ratings by up to 4.2×. I first put this down to the single slack, but that is wrong. With `pickup="distributed"` (below) the largest increase is unchanged, so a lost unit really does redistribute flow onto lightly loaded branches.
- The ring design is assumed. A breaker-and-a-half layout gives different adjacencies.

### E.9b Distributed pickup (2026-11-23)

With `pickup="distributed"`, generation lost in the first stage and injection lost to islands are shared by the remaining units in proportion to `pmax`, instead of landing on the slack. If an event islands the slack, the largest remaining unit becomes the reference, where the single-slack model would return `slack_islanded`. Single-slack remains the default.

Test: `test_distributed_pickup`. The result equals the single slack when nothing is lost, and equals a direct re-solve with the shared pickup.

Synthetic ring substations, κ = 1.2, all-P1 ratings:
- **IEEE 39 P4 (185), all-P1 ratings:**
  - single slack: 172 no action, 6 redispatch, 2 emergency violation, 5 slack-islanded;
  - distributed: 181 no action, 2 redispatch, 2 emergency violation, 0 slack-islanded.
  - On IEEE 39 the slack (bus 31) is radial through one transformer. The distributed pickup mainly resolves the slack-islanded events, and the rating rule matters more than the pickup: v8 ratings with the single slack gave 104 / 14 / 62.
- **IEEE 118:** unchanged from the single slack. Only 19 of its 54 units produce power.

