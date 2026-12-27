# 06 · Making guaranteed AC screening faster than brute force (Part H, 2026-11-28 to 2026-11-29)

This guide tells the whole story of Part H's speed work in one place: what the goal is, how it is measured, why
the screen was slow, what was changed and why each change keeps the guarantee, what did not work, and where it
stands. The detailed logs are [`paper3_ac_screening/notes/part_h_wallclock_sections.md`](../../paper3_ac_screening/notes/part_h_wallclock_sections.md)
(H.1–H.9, with the negative results) and [`paper3_ac_screening/notes/part_h9_speedups.md`](../../paper3_ac_screening/notes/part_h9_speedups.md)
(every H.9 change, its rigor argument and its before/after numbers).

## 1. The goal

Speed up AC contingency analysis (N-1 and N-1-1) by **excluding contingencies that provably cannot violate a
criterion**, with full confidence that nothing important was excluded. The screen is useful only if

> setup + screening + AC solves of the contingencies not excluded **<** AC solves of every contingency.

The theory (Parts C, F, G) already gave the guarantee: when the direct pair test passes, the pair's AC solution
exists in a proven box and its voltages are within proven bounds, rounding included. Part H asked whether that
guarantee can be had faster than solving everything.

## 2. How it is measured (`paper3_ac_screening/scripts/h9_endtoend.py`)

- **Brute force.** A sparse Newton solve of every N-1 and N-1-1 contingency from the base point, using the
  project's Newton implementation. A contingency *needs study* when Newton does not converge or a PQ voltage
  leaves the N-1-calibrated band of `acadjust.ac_vband`.
- **Screened.** Setup (the per-element tables), then the screening tiers, then Newton on every contingency not
  excluded. A contingency is **excluded** only when a tier proves its AC solution exists *and* every PQ voltage
  interval lies inside the band.
- **Safety check.** Every excluded contingency must be secure in the brute-force run. The number that are not is
  reported in every run. It has been 0 in every run.
- **Same conditions.** Both methods run on one core, measured as process CPU time, in the same run. Ratios within
  a run are the reliable number (other programs shared the machine during some runs).
- **Sampled networks.** On PEGASE 1354 only 100 of 1,430 elements were studied. Setup is then spread over few
  pairs, so the script also projects the full network: setup for every element, about N²/2 pairs at the measured
  rates and shares.

Earlier per-pair tables (H.1) compared per-pair costs and let the screen use 16 threads against Newton's one.
H.9 replaced them with this end-to-end measure, fixed before any of the code changes below.

## 3. Why the screen was slow

Profiling PEGASE 1354 (H.5) showed two things.

1. **Too many operator applications per pair.** The box search applied the pair operator about 34 times per
   pair. 24 of those were spent finding a direction for the final check (12 power-iteration steps for every pair).
2. **Each application was expensive.** The dense pair test ran one pair at a time, as matrix-vector passes over
   four dense nc × nvar matrices. The curvature bound `rhat` was memory-bound on a 36·nl coefficient array, and the
   box coefficients were recomputed in a Python loop.

Cost per pair = (applications) × (cost of one). Both factors had large slack.

One possibility was ruled out early: the base operator G0 = |E J0⁻¹| is **not sparse**. On PEGASE, the largest
256 of 2,447 entries per row hold only 69% of the row's mass. So the dense product stays, and the work went into
doing it less often and more cheaply.

## 4. The rule that keeps every change safe

The test has two kinds of computation, and they are treated differently.

| Kind | What it does | What a change may do |
|---|---|---|
| **Search** | Picard iterates, when to stop, the inflation direction, how many box rounds | Anything. The search only *proposes* a box. A poor choice can make a provable pair fail; it can never make an unprovable pair pass. |
| **Proof** | The strict check `up(a + G R̂_B(t)) < t` with `t ≤ B` | Only rigorous upper bounds, with floating-point rounding bounded. |

Every change is one of:
- a change to the search only;
- the same exact quantity, evaluated differently, checked to agree to rounding;
- a new rigorous upper bound, stated in the code's docstring and checked numerically against the old
  computation.

No change relaxes the proof. The brute-force safety check is a backstop, not the source of confidence.

## 5. What was changed, and why

| # | Change | Kind | Why | Effect |
|---|---|---|---|---|
| 1 | Picard stops at relative step 3e-2 (was 1e-6) | search | The check inflates the box by 2%, 10% or 50%; converging four orders tighter was wasted | fewer iterations |
| 2 | Check direction: the last Picard step first, power steps only for pairs that fail (was 12 steps for every pair) | search | Picard is itself a power iteration, so its last step already points along the Perron vector, for free | with #1: **about 34 → 7 applications per pair**, same coverage on IEEE 118, ACTIVSg200, PEGASE |
| 3 | Box rounds for pairs: 5 (was 8); singles keep 8 | search | Failing pairs used every round before giving up | ACTIVSg200: 9.7 → 8.2 ms per pair, same coverage |
| 4 | `rhat` by 3 × 3 blocks per branch side and part (was term by term) | same quantity | The same products in a different order; the rounding bound covers any order | 2–3× faster, equal to 1e-15 |
| 5 | Six coefficients per block instead of nine | same quantity | Each block is symmetric, so three entries were duplicates; the cost was memory traffic | with #4: `rhat` about **4×** faster on PEGASE |
| 6 | Box coefficients for a batch of boxes (`term_coefs`) | same quantity | The interval Hessian bounds are elementwise, so they vectorize over boxes | bit-for-bit equal; 2–6× faster |
| 7 | Exact cancellation \|M0 + F N⁻¹ W\| kept only on a local block of the dense pair operator; triangle inequality elsewhere; pairs batched | new bound | The cancellation that matters is near the outage, even though G0 itself is not local | PEGASE: same 92.3% coverage, bounds within 2%, **4×** faster |
| 8 | The second dense product (the Lemma R1 excess exc0 V) bounded from \|M0\| V plus a rank-one term | new bound | G0 is \|M0\| plus a rank-one term plus rounding, by construction | one dense product per application instead of two |
| 9 | The remaining dense product in float32 on rounded-up inputs, inflated by float32's γ bound | new bound | All inputs are nonnegative, so rounding up then multiplying gives an upper bound; float32 halves the memory traffic | 2× faster product; at most 0.03% looser; coverage unchanged |
| 10 | The pair's linear step from per-element tables (M0 q_p = M0 q_k + M0 q_j; triangle inequality for the absolute terms) | new bound | Linearity and the triangle inequality split the three per-pair dense products over the two elements | three dense products fewer per pair; radii equal to 1e-7 |
| 11 | Factor absolute values formed once; factor gathers cached while the active pairs don't change; block rows vectorized; whole operator kept while nc × nvar ≤ 2e5 | engineering | Copies and Python loops | 10–30% each |

The rigor argument and the before/after numbers for each row are in
[`part_h9_speedups.md`](../../paper3_ac_screening/notes/part_h9_speedups.md) §3.

## 6. What did not work, and why

All parts of the project: methods tried.

| Tried | Why it was tried | What happened | Why |
|---|---|---|---|
| Closed-form box (one quadratic per pair instead of Picard; H.2) | Remove the iteration | Rigorous, but not faster, and it proves fewer pairs | The fit along one ray is looser than the iteration's fixed point |
| A local (clustered) operator (H.2) | Avoid the dense product | Loses too much | The curvature R̂ is spread over the whole network |
| Sparse-plus-tail majorant of G0 (H.5) | Avoid the dense product | Ruled out by measurement | G0 is not concentrated (69% of a row's mass in its top 10%) |
| One shared box per family of pairs with the same first outage (H.6, `pair_family`) | Share the dense product across many pairs | Sound and keeps coverage, but not cheaper | The shared linear term is the maximum over the family; each member's response spreads across the network, so families split down to single pairs |
| Majorants of the dense product from element profiles or earlier iterates (H.7) | Replace the product by an O(n) ratio | Profiles: sound but coverage 86% → 44%; anchors: no reuse | A pair's curvature shape is not the sum of the singles' shapes, and some coordinate always moves by more than 2% per step |
| A norm-wise (Kantorovich) proof with sparse factorizations (H.8) | A sparse proof | Valid only near the true solution | At the linearization point the outage's step is far too large for a norm-wise contraction; it suits a proof after a Newton solve (H.3), not a screen |

## 7. Results

The final runs, with the code at commit 2f29fd9. Pipeline: setup, then the direct pair test, then Newton on what
is left.

| Network, loading | Contingencies | Actually need study | Brute force | Screen + Newton on the rest | Speed-up | Pairs excluded | Unsafe exclusions |
|---|---|---|---|---|---|---|---|
| IEEE 118, light (λ 0.8) | all: 177 N-1, 15,502 N-1-1 | 12 | 143.1 s | 35.9 s | **3.98×** | 91.0% | 0 |
| IEEE 118, base (λ 1.0) | same | 48 | 149.0 s | 51.5 s | **2.89×** | 83.2% | 0 |
| IEEE 118, stressed (λ 1.2) | same | 2,614 | 149.1 s | 83.0 s | **1.80×** | 63.9% | 0 |
| ACTIVSg200, base | all: 173 N-1, 14,723 N-1-1 | 122 | 161.6 s | 120.1 s | **1.35×** | 55.5% | 0 |
| PEGASE 1354, base | 100 of 1,430 elements: 100 N-1, 4,946 N-1-1 | 5 | 114.5 s | 184.6 s | 0.62× measured; **1.02×** projected for the full network | 80.8% | 0 |

How IEEE 118 at λ 1.0 moved under the same benchmark: 0.73× before the H.9 changes, 1.77× after the first round
(tolerance 1e-2 and 2 power steps for every pair, #6, the #7 size rule; commit de674e4), 2.89× after all of them. The excluded share stayed at 83.2% throughout: the speed-up is in the
cost of the test, not in what it excludes.

### By breaker-to-breaker sections (H.10)

The same benchmark over sections instead of branches (`zones=tapped`): one data-free rule merges the two branches
of every two-branch bus without generation into one section, and a section's outage loses the buses it isolates.
Contingencies that isolate the reference bus are not valid (`p6bound.common.zones`; the first version of this table
counted them, see H.11).

| Network | Sections | Section pairs | Brute force | Screen + Newton on the rest | Speed-up | Pairs excluded | Unsafe exclusions |
|---|---|---|---|---|---|---|---|
| IEEE 39 | 33 | 518 | 7.3 s | 7.0 s | 1.04× | 11.2% | 0 |
| IEEE 118 | 144 | 10,292 | 122.9 s | 34.1 s | **3.61×** | 88.5% | 0 |
| ACTIVSg200 | 189 | 17,740 | 240.9 s | 154.5 s | **1.56×** | 73.9% | 0 |

### The bounding-set search on the same pipeline (H.12)

The minimum bounding-set search (Part F) now runs on this pipeline (`ACVoltageSearch(pipeline="direct")`): the
direct test's proved voltage intervals are the keys, and the pairs the search must look at are solved by Newton, as
brute force solves them. It finds the same violated criteria and the same minimum bounding set as brute force on
every study below, and every pair it does not evaluate is excluded by a rigorous bound. One core, same process:

| Study | Search | Brute force | Speed-up | Minimum set, search / brute |
|---|---|---|---|---|
| IEEE 118, sections | 31.9 s | 107.1 s | **3.36×** | 14 / 14 |
| IEEE 118, branches | 52.4 s | 163.5 s | **3.12×** | 18 / 18 |
| ACTIVSg200, sections | 142.7 s | 212.8 s | **1.49×** | 14 / 14 |
| ACTIVSg200, branches | 151.3 s | 201.6 s | **1.33×** | 25 / 25 |

With the thermal criteria as well (H.13, one per branch): 2.95× and 3.10× on IEEE 118, 1.65× and 1.12× on
ACTIVSg200 (sections, branches), with the same violated branches and minimum sets as brute force.

Proving each evaluated pair as well (`evaluation="proof"`) costs more than the Newton solves themselves: 2.41× on
IEEE 118 sections, 0.69× on ACTIVSg200. Details in
[`part_h_wallclock_sections.md`](../../paper3_ac_screening/notes/part_h_wallclock_sections.md) H.12.

## 8. What limits each network now

- **IEEE 118:** setup and the test take 22.5 of the 51.5 s; the other 29 s are Newton on the 17% of pairs left.
  Both the test's cost and its coverage limit it now.
- **ACTIVSg200:** the test costs 2.4 ms per pair against 11 ms for Newton, but it proves 55.5%, so Newton on the
  other 45% is two thirds of the total. The limit is coverage: tightening the proof itself (the curvature bound,
  the linear term, the box caps).
- **PEGASE 1354:** the test proves 80.8%, and it is not a stressed system (only 5 of 4,946 sampled pairs violate).
  The setup was 42% of the sampled run; H.15 (below) cut it from 768 to 303 ms per element, and the sample went
  from 0.62× to 0.87× (projected full network 1.02× → 1.08×). H.16 cut the test's cost per pair from 0.72 to 0.57
  of a Newton solve (sample 0.99×, projected 1.28×). The limit is still the test's cost per pair, which grows like
  n². That cost is now spread over the one
  dense product per application, `rhat`, the low-rank terms, the box coefficients and Python overhead, 1–3 ms
  each. The dense product grows like n² per application, so larger networks need fewer applications or a cheaper
  operator.

Every setting changed in §5 is a fixed rule, the same for every network. None was set per network; the block
size follows the operator's size by one rule.

## 8a. The setup on PEGASE (H.15, 2026-11-30)

The setup was slow on PEGASE, but not because its operator is denser. Per row of `|E J0^-1|`, 90% of the mass sits
in 10% of the entries on PEGASE (241 of 2,447) against 20–31% on IEEE 118 and ACTIVSg200, and a row has about the
same number of effective entries (participation ratio 29–35) as on the smaller networks. PEGASE has a long tail
(the last 10% of the mass over about 2,200 entries): the slow fall-off of a meshed network's sensitivities, which a
rigorous bound cannot drop. The cost came from how the setup used the operator:
- every element formed its own dense `|E J_o^-1|` and ran matrix-vector products with it. The single fixed points
  now use the pair test's factored operator (shared `|M0|` product in batches, rank-R correction, cancellation on a
  block), so a batch of elements shares one matrix-matrix product;
- the strict check ran 30 power steps for every element on every box round, also for rows that had not converged
  and so could never count. It now checks converged rows only, Picard direction first.

Setup per element: 768 → 303 ms (PEGASE), 32 → 20 ms (ACTIVSg200), 12 → 5 ms (IEEE 118); the same pairs are
excluded on all three, with 0 unsafe exclusions. Details and the measurements:
[`part_h9_speedups.md`](../../paper3_ac_screening/notes/part_h9_speedups.md) §7.

## 8b. The pair test on PEGASE (H.16, 2026-12-01)

On an unstressed network almost every pair is two distant outages whose own boxes are already proven. On the PEGASE
sample, 94% of pairs have both elements proved alone, and the coupling is below 0.1 for 99%. The direct test still
started each pair from its linear part and grew the box over up to five rounds.

It now starts the box and the Picard iteration from the sum of the two single fixed points (`pair_start="singles"`,
the default). The iteration and the strict check are unchanged. Round 1 proves 92% of its pairs instead of 45%, and
applications per pair drop from 6.4 to 4.9.

| Network | Test per pair, ratio to Newton | Pairs excluded | Unsafe | Speed-up |
|---|---|---|---|---|
| IEEE 118 | 0.10 | 83.2% | 0 | 3.42× |
| ACTIVSg200 | 0.19 | 55.8% | 0 | 1.46× |
| PEGASE 1354 sample | 0.57 (was 0.72) | 80.8% | 0 | 0.99× measured; 1.28× projected for the full network (was 1.08×) |

- *Tried and dropped:* a one-shot check at the singles' sum, and smaller cancellation blocks.
- *Overall:* with H.15, the PEGASE sample went from 0.62× to 0.99×.
- *What is left:* the per-pair work still grows like n², against Newton's roughly n. Larger networks need the O(n)
  test from per-element tables that H.8 describes. The interaction it must bound is about 4–5% of the pair's fixed
  point here.

Details: [`part_h9_speedups.md`](../../paper3_ac_screening/notes/part_h9_speedups.md) §8. The accuracy each of these devices gives up, and the
setting with all of it back (`profile="tight"`), are in [`07_accuracy_and_speed.md`](07_accuracy_and_speed.md).

## 9. Reproducing

```bash
uv run python paper3_ac_screening/scripts/h9_endtoend.py case118 pipes=direct            # also lam=0.8, lam=1.2
uv run python paper3_ac_screening/scripts/h9_endtoend.py case_illinois200 pipes=direct
uv run python paper3_ac_screening/scripts/h9_endtoend.py case1354pegase n_el=100 pipes=direct
```

Each writes `paper3_ac_screening/results/h9_endtoend_<case>_<lam>.json`. `pipes=` also accepts `cheap`, `cheap+direct` and
`cheap+scan+direct` (the scalar scan and the per-element-box scan before the direct test). On IEEE 118 neither
scan pays for itself in front of the direct test. Times: about 3–4 min for IEEE 118 or ACTIVSg200, about 6 min for
the PEGASE sample.
