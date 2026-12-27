# Minimum Bounding Sets for NERC P6 (N-1-1): Studies, Results, and Findings

Timothy N. Thacker, University of Tennessee / CURENT. Sept. 29 – Oct. 6, 2026.

This report covers every study behind the paper *Exact Minimum Bounding Sets for NERC P6 (N-1-1) Thermal and Voltage Contingency Analysis in Linear Network Models* (revision 3): what was asked, what was proved, what was computed, and what was found, including the negative results. Section and proposition numbers refer to `paper/P6_bounding_paper_rev3.pdf`.

| Where | What |
|---|---|
| `paper/` | Current paper: PDF, LaTeX source, bibliography, tables, figures |
| `code/` | All study scripts. `code/README.md` says which script produces which result |
| `results/` | JSON and NPZ outputs of every study |
| `previous_versions/` | The original preview, rev1 (long paper and response letter), rev2 (DC-only short paper) |

---

## 1. The question

NERC TPL-001-5.1, category P6, is the loss of one element, then System adjustments, then the loss of a second element. With |E| elements there are |E|(|E|−1) ordered sequences, and each must be checked against every monitored facility. A 10,000-element model has about 10⁸ sequences. Planners usually pick a subset by ranking single-outage severity. A ranking orders the work but does not bound what it skips.

The project asks whether one can compute, **with proof, the smallest set of sequences whose study bounds every other sequence**, without evaluating all of them.

**Definition (paper, Def. 1 and Prop. 1).**
- A set *bounds* a family of criteria if, for every violated criterion (a branch flow direction, or a bus voltage limit) and every study case, its worst value over the set equals its worst value over all sequences.
- The *minimum bounding set* S* contains one worst sequence per violated criterion. When several sequences tie for worst, S* is a minimum hitting set of the tie sets, computed exactly by integer programming.

## 2. What was proved

| Result | Model | Status |
|---|---|---|
| Pair flow is an exact 2×2 Woodbury formula. The coupling of two outages is κ = c², with c a cycle-space cosine | DC | Proved (Prop. 2) |
| Interaction bound \|Δ×\| ≤ \|c\|/√(1−\|c\|) · ξ_m ‖(S_k,S_j)‖, in separable form with \|S_k\|+\|S_j\| | DC | Proved (Prop. 3) |
| Tightness: the ℓ2 constant is exact and the separable constant is within √(1+ε) | DC | Proved for Gram-consistent configurations. That such a configuration is realized by an actual network is not shown |
| Coupling budget Σ_j κ_kj(1−Φ_jj) = Φ_kk and a count of strongly coupled pairs | DC | Proved. The count is loose, and vacuous on the two smallest systems |
| Multi-branch elements (same bounds with a principal-angle cosine) | DC | Proved, and checked numerically |
| Ranking rules that use only single-outage impacts can miss violating pairs | DC | Proved by construction (4-bus example) |
| Best-first search: exact worst pair, instance-optimal for its bounds, a priori work bound per criterion | Any linear model with valid bounds | Proved |
| Helly witness bound for adjustment between contingencies: at most d+1 rows show failure, at most d fix the cost | DC with LP adjustment | Proved |
| Voltage pairs, decoupled model: exact Woodbury formula; a priori separable bound needing only positive definiteness | Decoupled B″ model | Proved (Prop. 6) |
| Voltage pairs, linearized AC model: exact 8×8 Woodbury formula; a posteriori separable bound | One Newton step from the AC base | Proved (Prop. 7). No useful a priori bound exists (§5) |
| Per-pair AC guarantee (affine-covariant Newton–Kantorovich) | AC | Standard theorem (Deuflhard 2004). Constant computed exactly from the quadratic structure |
| Uniform AC remainder that would let the search skip AC pairs | AC | **Not available** (§6, gaps) |

## 3. Study 1: thermal criteria in the DC model

**Setup.**
- **Systems.** IEEE 118, ACTIVSg200, PEGASE 1354 and PEGASE 2869, run with synthetic ratings R = 1.25·max(N-1 max flow, 25th percentile). The factor 1.25 follows Kaplunovich & Turitsyn; the floor was added. ACTIVSg200 and ACTIVSg2000 were also run with their native RATE_A.
- **Loading.** The factor λ scales all injections.
- **Monitoring.** All non-bridge branches are contingencies, and all branches are monitored.

### 3.1 Exactness and size of S* (λ = 0.8, ε = 0.02)

| System | Violated criteria | Violating pairs | \|S*\| | Search evals | Brute-force evals | Reduction | Search / brute time (s) |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 78 | 70 | 47 | 1.4e4 | 2.9e6 | 203 | 0.13 / 0.08 |
| ACTIVSg200 | 120 | 132 | 48 | 2.3e4 | 3.6e6 | 158 | 0.26 / 0.06 |
| PEGASE 1354 | 657 | 716 | 366 | 2.0e6 | 2.0e9 | 1,007 | 9.7 / 48 |
| PEGASE 2869 | 1,616 | 1,736 | 893 | 1.5e7 | 3.3e10 | 2,221 | 64 / 1,494 |

- **No mismatches.** Over every λ from 0.6 to 1.0 and every ε from 0.01 to 0.3, the search returned the brute-force worst value of every violated criterion and flagged nothing else.
- **Effort.** The search needs 130 to 3,800 times fewer pair evaluations. The reduction grows with system size and shrinks under stress.
- **Wall-clock time.** The search wins only on the large systems: about 5× faster on PEGASE 1354, 23× on PEGASE 2869 and 7–9× on ACTIVSg2000. On the small systems the vectorized brute force is as fast.
- **Hidden cost.** The search's own bound computations are not free: 1.1e6 against 2.9e6 brute-force evaluations on IEEE 118, and 7.0e8 against 3.3e10 on PEGASE 2869.
- **Choice of ε.** It changes the effort, never the answer, and the effort is lowest near 0.01–0.02.
- **Size of S*.** S* is small and grows more slowly than the number of violating pairs. On PEGASE 2869, 893 sequences bound 1,616 violated criteria out of 7.2 million pairs.

### 3.2 The interaction bound in practice
- **Random triples.** On about 15,000 random (k, j, m) triples per system, every sample lay below the bound. The largest ratio of interaction term to bound was 0.998–0.999 on the three smaller systems and 0.65 on PEGASE 2869, where few sampled pairs are strongly coupled.
- **Budget identity.** It holds to within 3e-12 on every system.
- **Strong pairs.** They are a small fraction of all pairs, for example 6,904 of about one million on PEGASE 1354 at ε = 0.1.

### 3.3 Comparison with the filter of Kaplunovich & Turitsyn (reimplemented)
- **Light load.** The filter needs fewer evaluations: 1/3 to 1/2 of the search on the small systems at λ = 0.6, and 1/8 on PEGASE 1354, because it drops whole first contingencies.
- **Under stress.** The filter needs 24–82× more evaluations at λ = 1.0, and 83× more on PEGASE 2869 at λ = 0.8. Its bound computations exceed the brute-force count everywhere, and on PEGASE its run time is about that of brute force.
- **Different targets.** The filter lists every violating pair; the search finds the worst pair of each criterion.
- **Total operations.** Counting evaluations and bound computations, the filter needs 1.2–2.7× the brute-force count and the search 0.02–0.56×, so the search needs 2.5–84× fewer operations at every point. The filter's list of violating pairs is 1.1–4.9× longer than S* (up to 4,289× with native ratings). Full comparison: `reports/KT_comparison.md`.
- **Negative results.** Adding the filter's first-contingency cap to the search changed the evaluation count by less than 1% (`search_cap.py`). A variant that tightens the strong caps lazily cut bound computations about 2.3× but ran about 9× slower in Python (`search_lazy.py`).

### 3.4 Native ratings (no guaranteed N-1 margin)
- **ACTIVSg2000, λ = 1.0.** Nine branches are already overloaded by some single outage. S* has 673 sequences for 961 violated criteria. The search needed 5.6e6 evaluations, 2,184× fewer than brute force and about 9× faster; the filter needed 8.5e8.
- **ACTIVSg2000, λ = 1.1.** Every non-islanding pair violates something. S* = 885 and the search needed 1.0e7 evaluations, against about 1.0e10 for the filter.
- **Exactness** was unaffected.

### 3.5 Several study cases
The study cases were λ = 0.6, 0.8 and 1.0, plus an alternative dispatch at λ = 0.8. The envelope set is about half the sum of the per-case sets:

| System | Envelope S* | Sum of per-case sets |
|---|---|---|
| IEEE 118 | 109 | 210 |
| ACTIVSg200 | 78 | 192 |
| PEGASE 1354 | 758 | 1,524 |

### 3.6 Ranking rules miss worst cases
A rule that pairs the ten worst single outages of each branch misses the worst sequence for:
- 6 of 78 criteria on IEEE 118;
- 40 of 120 on ACTIVSg200;
- 51 of 657 on PEGASE 1354.

In one PEGASE 1354 worst pair, one element ranks 1,428th of 1,429 by its single impact.

### 3.7 Adjustment between contingencies (IEEE 118)
**Controls.** 54 generators limited to ±10% of capacity, with optional load interruption at 99 buses at 1,000 per MW.

| λ | Pass | Secured by redispatch | Fail, redispatch only | Fail, with load interruption | Max interruption (MW) | Max witness, secured/failed |
|---|---|---|---|---|---|---|
| 0.8 | 100 | 54 | 23 | 4 | 50.5 | 3/1, then 5/2 |
| 0.9 | 69 | 70 | 38 | 7 | 80.6 | 4/3, then 7/1 |
| 1.0 | 44 | 65 | 68 | 17 | 144.0 | 4/4, then 8/2 |

- **Witness sizes** are tiny against the Helly bounds of 54 and 153.
- **Remaining failures** are ramp-limited: with unrestricted ramping every first contingency is secured.
- **Common-adjustment failures.** Five first contingencies at λ = 1.0 fail with a common adjustment although each second contingency in the witness passes on its own.

## 4. Study 2: voltage criteria in the decoupled model (DC analogue)

DC power flow has no voltage magnitudes. The closest analogue for voltage is the decoupled reactive model:
- B″ is the symmetric part of −Im Ybus on the PQ buses, taken at the solved AC base.
- An outage removes the branch's series term, keeping line charging and shunts.
- It returns the branch's base reactive withdrawals as an injection g_o.
- The pair change is a 2×2 Woodbury formula, ΔV = (B″ − V_O V_Oᵀ)⁻¹ Σ g_o.

**Bound (Prop. 6).** The interaction is bounded by γ̄_i·K_kj, where:
- the bound is separable for weak pairs: voltage cosine ≤ ε and cross terms η ≤ ε·η̄;
- it needs only positive definiteness of B″ before and after the pair;
- B″ is not a Laplacian, because line charging gives negative shunt terms, so the thermal projector results do not carry over.

**Criteria.**
- Limits are 0.95 ≤ V ≤ 1.05 p.u. at the PQ buses.
- Criteria already violated in the base case are excluded: 2 on IEEE 118 and 284 on PEGASE 1354 at λ = 1.0.

**Checks.**
- The pair formula matched direct solution to 1e-16.
- The bound held on every sampled bus and pair, to within 1e-17.
- No pair violated positive definiteness on any system.

## 5. Study 3: voltage criteria in the linearized AC model

**Why a second model.** The decoupled model omits the reactive losses of the active power that an outage redistributes. Against AC it correlates only 0.77–0.84 (§6.3). The linearized AC model keeps this coupling.

**Model.** It is one Newton step from the AC base, J_{−O}Δx = −F_{−O}(x_b), in rectangular voltages.
- A branch outage changes at most four rows and four columns of J: J − J_{−o} = R_o G_o C_oᵀ.
- The released terminal power is q_o.
- Woodbury gives an exact pair formula with one 8×8 solve: ΔV^{kj}_i = W_ik x_k + W_ij x_j (Prop. 7).
- It was validated against a direct solve of the linear model to 3e-14.

**No a priori separation.** The natural coupling matrix E of the pair system is not small:
- On IEEE 118 the median of ‖E‖ over all pairs is 0.41, and a quarter of the pairs have ‖E‖ ≥ 1.
- The cause is that J is not symmetric and the stamps of neighbouring branches interact through active–reactive coupling.
- So no counterpart of Prop. 6 is available.

**A posteriori separation (what the search uses).**
- Solve every pair's 8×8 system once, and store x_O and y = x_O − x^s.
- A pair is weak if ‖y_o‖ ≤ ε‖x^s_o‖ for both outages. The interaction is then at most ε(‖W_ik‖‖x^s_k‖ + ‖W_ij‖‖x^s_j‖).
- Strong pairs get the cap s(ΔV^k+ΔV^j) + ‖W_ik‖‖y_k‖ + ‖W_ij‖‖y_j‖.
- The preprocessing is one small solve per pair. What the search saves is the evaluation of every pair at every bus.

**Collapse pairs.** 538 pairs of PEGASE 1354 and 14,583 of PEGASE 2869 (0.2% of its pairs) have a singular pair matrix in the linear model. They are excluded and listed for AC study.

### 4–5 results: both voltage models (λ = 1.0, ε = 0.02)

| System | Model | PQ buses | Criteria | Violated | Violating pairs | \|S*_V\| | Strong pairs | Search evals | Brute-force evals | Reduction | Search / brute time (s) | Mismatches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IEEE 118 | Decoupled | 64 | 126 | 17 | 2,202 | 11 | 2.3% | 2.90e+03 | 9.92e+05 | 342 | 0.0 / 0.1 | 0 |
| IEEE 118 | Linearized AC | 64 | 126 | 22 | 2,846 | 15 | 29.9% | 2.81e+03 | 9.92e+05 | 353 | 0.2 / 0.1 | 0 |
| ACTIVSg200 | Decoupled | 162 | 324 | 59 | 368 | 14 | 31.5% | 1.11e+04 | 2.39e+06 | 215 | 0.1 / 0.0 | 0 |
| ACTIVSg200 | Linearized AC | 162 | 324 | 87 | 485 | 19 | 58.3% | 4.35e+04 | 2.39e+06 | 55 | 0.4 / 0.1 | 0 |
| PEGASE 1354 | Decoupled | 1,094 | 1,904 | 202 | 223,175 | 96 | 2.5% | 3.14e+05 | 1.12e+09 | 3,554 | 2.4 / 27.6 | 0 |
| PEGASE 1354 | Linearized AC | 1,094 | 1,904 | 281 | 228,316 | 131 | 6.5% | 3.56e+05 | 1.12e+09 | 3,138 | 19.5 / 69.8 | 0 |
| ACTIVSg2000 | Decoupled | 1,611 | 3,222 | 721 | 381,654 | 369 | 4.1% | 1.31e+06 | 6.11e+09 | 4,685 | 25.8 / 174.7 | 0 |
| ACTIVSg2000 | Linearized AC | 1,611 | 3,222 | 890 | 344,766 | 372 | 5.5% | 3.52e+05 | 6.11e+09 | 17,366 | 75.7 / 439.7 | 0 |
| PEGASE 2869 | Decoupled | 2,359 | 4,349 | 432 | 1,703,704 | 208 | 1.2% | 7.12e+06 | 1.71e+10 | 2,397 | 60.2 / 747.4 | 0 |
| PEGASE 2869 | Linearized AC | 2,359 | 4,349 | 650 | 1,661,479 | 281 | 3.2% | 2.71e+06 | 1.70e+10 | 6,290 | 155.8 / 1333.4 | 0 |

- **Exactness.** In both models the search reproduced the brute-force worst case of every violated voltage criterion and flagged nothing else. This held at every loading (0.8 and 1.0 where run) and every ε tested (0.005–0.05).
- **Effort.** The reduction in pair–bus evaluations was 215 to 4,700 for the decoupled model and 55 to 17,000 for the linearized model.
- **Size of S*_V.** In the decoupled model, 11 to 369 sequences bound 17 to 721 violated criteria, and in the linearized model 15 to 372 sequences bound 22 to 890.
- **Strong set.** It is a few percent of the pairs in the decoupled model, except on ACTIVSg200 (31%), where branches are short and close together. It is 30–58% in the linearized model on the small systems, and there the search works almost entirely through the strong caps.
- **Ties.** They are common for voltage: up to 3,802 pairs fall within 1e-9 p.u. on PEGASE 2869, because many second outages do not change a bus voltage measurably once the first outage dominates. |S*_V| is the exact minimum hitting set of the full tie sets.

  An earlier run truncated each tie set at 50 pairs. That overstated |S*_V| slightly, for example 9 instead of 8 on IEEE 118 at λ = 0.8. All numbers here use the full tie sets.
- **A relative-limit variant** was tried first: a voltage-change limit of 1.25 × the N-1 maximum, mirroring the thermal ratings. It made almost every criterion "violated" (1,569 of 2,188 on PEGASE 1354), because many buses barely move under any single outage. It was dropped in favour of the absolute 0.95/1.05 limits that TPL studies actually use.

## 6. Study 4: the AC equations (IEEE 118, all 15,502 non-islanding pairs)

**AC model.** λ = 0.8 and 1.0, with:
- generators at fixed voltage set points and **no reactive limits**;
- constant-power loads;
- fixed taps;
- MVA ratings from the same 1.25 rule applied to AC N-1 apparent power.

### 6.1 Per-pair guarantee (affine-covariant Newton–Kantorovich)
| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| Pairs solved by Newton | 15,502 | 15,501 |
| Guarantee at the linear prediction / after 1–3 Newton steps | 7,118 / 8,384 | 5,161 / 10,340 |
| No guarantee | 0 | 1 (lines 45–46 + 45–49; Newton also fails) |
| Guaranteed radius / actual error, median (max) | 1.017 (1.95) | 1.012 (1.98) |
| AC thermal \|S*\|: brute force / from the guarantees alone | 41 / 41 | 77 / 77 |
| AC low-voltage \|S*\| (V < 0.95 at any PQ bus): brute force / guarantees | 12 / 12 | 22 / 22 |

- **Cost.** The guarantee needs one Jacobian factorization per pair, as much as a power flow. It makes a candidate list exact; it does not shrink the list.
- **Classical max-norm Kantorovich test.** It is vacuous here. Its Lipschitz constant is 3,095, and on 200 random pairs the median Kantorovich quantity was 52, with only 1 pair below ½.

### 6.2 DC thermal set vs AC
- **Agreement.** The DC worst pair is the AC worst pair (rank 1 in the DC ordering) for 60 of 67 and 109 of 136 AC-violated branches. It is within the DC top 5 for 67/67 and 135/136.
- **Understatement.** Where the DC pair differs from the AC worst pair, its AC loading can be up to 21% below the AC worst (ratio 0.79 at λ = 1.0).
- **Outlier.** One AC worst pair sits at DC rank 168. That overload is driven by depressed voltages, not by redistributed active power.
- **A DC-guided AC list** (the DC top 5 per branch) needs 196 and 331 AC solves, against 15,502.

### 6.3 Voltage models vs AC (limits 0.95/1.05; base-violated criteria excluded)

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| AC-violated voltage criteria (low / high) | 23 (21 / 2) | 30 (29 / 1) |
| AC \|S*_V\| | 13 | 23 |
| **Decoupled model** | | |
| Violated / \|S*_V\| | 13 / 8 | 17 / 11 |
| AC-violated criteria missed | 11 | 15 |
| Flagged but not violated in AC | 1 | 2 |
| AC worst pair at model rank 1 / top 5 | 18 / 21 | 19 / 23 |
| Model set contains an AC worst pair | 11 of 23 | 14 of 30 |
| Correlation of ΔV with AC | 0.836 | 0.769 |
| **Linearized AC model** | | |
| Violated / \|S*_V\| | 22 / 14 | 22 / 14 |
| AC-violated criteria missed | 1 | 9 |
| Flagged but not violated in AC | 0 | 1 |
| AC worst pair at model rank 1 / top 5 | 20 / 22 | 24 / 26 |
| Model set contains an AC worst pair | 22 of 23 | 20 of 30 |
| Correlation of ΔV with AC | 0.985 | 0.975 |

Where the linearized model misses:
- **Near-limit buses.** Six of the nine misses at λ = 1.0 are buses where the AC worst drop exceeds the limit by less than 10%, and the linear drop of the same pair is 7–42% smaller.
- **A strongly nonlinear outage.** The other three misses, and the single miss at λ = 0.8, involve the loss of the transformer from bus 8 to bus 5. Together with the transformer from bus 30 to bus 17, it depresses bus 33 by 0.045 p.u. in AC, while the linear model predicts a small *rise*.
- **The worst pair overall.** Lines 45–46 + 45–49 put bus 45 at 0.78 p.u. at λ = 0.8, and the pair has no AC solution at λ = 1.0. The linearized model ranks it first for buses 44–45 but predicts a drop of only 0.079 p.u. instead of 0.22. The decoupled model ranks it third and predicts 0.006.
- **Adding the reactive losses of redistributed active power to the decoupled model** (`v_coupling_test.py`) improved its flagged count only slightly: from 13 to 15 of 21 low-voltage buses at λ = 0.8, and from 19 to 22 of 31 at λ = 1.0. That is the reason the full linearized model was adopted.

## 7. Findings

1. **The minimum bounding set is small.** For flows it is roughly half the number of violated criteria, and smaller than the number of violating pairs. For voltages it is smaller still, because one pair is often the worst case for many buses.
2. **In linear models it can be computed exactly** without evaluating every pair at every facility. The search matched brute force on every run (0 mismatches over all systems, loadings and ε). It used 130 to 3,800 times fewer pair evaluations for flows and 55 to 17,000 times fewer pair–bus evaluations for voltages.
3. **For flows the theory is essentially complete.** The interaction bound is tight up to √(1+ε), and the strong set is small. Its a priori count is valid but loose.
4. **For voltages the choice of model matters more than the search.**
   - The decoupled model has the nicer theory (an a priori bound) but is a poor guide to AC voltages: it misses about half of the AC violations.
   - The linearized AC model misses about one in five, mostly near the limit, at the price of a per-pair preprocessing step and a larger strong set.
   - The linearized model should be the linear starting point for P6 voltage work.
5. **Ranking rules are unsafe.** This is both a theorem and an observation: a top-10 rule missed up to a third of the worst cases.
6. **Adjustment between contingencies is decided by very few second contingencies:** at most 8, against Helly bounds of 54 and 153.
7. **Against AC, the linear sets are good starting lists but not bounds.**
   - The DC thermal set captures the AC worst pair within its top five for all but one branch, but can understate the loading by 21%.
   - The linear voltage sets understate exactly the pairs that matter most, those near voltage collapse.
8. **Per-pair AC guarantees work and are tight** (within 2× of the true error, usually within 2%). They reproduce the AC minimum sets from the candidates alone, but cost one factorization per pair.

## 8. Gaps and open problems

1. **No AC exclusion.** No uniform bound yet lets the search skip a pair in AC. A rank-two analogue of the cycle-space bound for the AC Jacobian is needed. The classical max-norm Kantorovich form is vacuous on IEEE 118.
2. **No link from linear to AC values.** Nothing bounds |AC − linear| for a pair that is not evaluated. Empirically the gap is small for DC flows and for the linearized voltage model, and large for the decoupled model.
3. **Large deviations and collapse.** Pairs far from the base state, including pairs with no AC solution, are the ones every linearized model understates most. A guarantee for them needs a bound over a region of the solution set, not at a point.
4. **Cost of the AC guarantee.** It needs one factorization per pair. It makes a candidate list exact but does not reduce the number of AC solves.
5. **Discrete controls.** Generator reactive limits, tap changers and switched shunts were not modelled. Each switching state changes F and needs its own guarantee. The AC study's omission of Q-limits probably flatters the voltage results.
6. **Linearized voltage model has no a priori strong-set bound.** The coupling ‖E‖ is ≥ 1 for a quarter of the IEEE 118 pairs. The strong set has to be found by preprocessing every pair.
7. **Smaller open items:**
   - the a priori strong-set count for flows is loose (×50–100);
   - multi-branch elements were tested only through the projector identity;
   - injection-type events (shunts, HVDC poles) are not treated;
   - the adjustment study uses one system and one ramp model;
   - a combination of the Kaplunovich–Turitsyn filter with the search is untested beyond the 1% cap experiment.

## 9. Reproducibility

- **Environment.** Python 3.13, NumPy, SciPy (`milp` for hitting sets), pandapower (case data, AC base solutions) and matpowercaseframes (ACTIVSg2000 `.m` file). One core, no GPU.
- **Test systems.** IEEE 118, ACTIVSg200 (`case_illinois200`), PEGASE 1354, PEGASE 2869 (pandapower); ACTIVSg2000 (MATPOWER file `case_ACTIVSg2000.m`, Texas A&M synthetic grid).
- **Main entry points.** See `code/README.md` for the full map.
  - `study.py` / `run_all.py`: DC thermal search and brute force, giving `results_*.json`.
  - `vdec.py <case> <lams> <eps>`: decoupled voltage study, giving `vres_dec_*.json`.
  - `vsearch.py <case> <TAG> linearized <lams> <eps>`: linearized voltage study, giving `vres_<TAG>_linearized.json`.
  - `ac_study.py`, `ac_refine.py`, `ac_loads.py`, `ac_dcguided.py`, `vac2.py`: the AC studies.
  - `make_tables2.py`, `make_vtables.py`, `make_figs*.py`: tables and figures for the paper.
  - `paper/build.py`: builds the PDF (IEEEtran; inlines the tables).

## 10. Version history

| Version | Content |
|---|---|
| Original (preview) | Long paper with thermal results, an unvalidated voltage appendix and AC remainder claims |
| rev1 | sharper bound, multi-branch elements, Kaplunovich–Turitsyn baseline, native ratings, load interruption, AC gaps (19 pp.) |
| rev2 | DC-thermal-only short paper (9 pp.). "Certified" wording removed; references cut to those verified |
| rev3 (this) | Adds voltage criteria in two linear voltage models (decoupled with a priori bound; linearized AC with a posteriori bound), results on five systems, and an AC section with gaps |
