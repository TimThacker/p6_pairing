# H.9 record: how the screen was made faster than brute force (2026-11-28 to 2026-11-29)

This is the full record of the computational changes behind the H.9 end-to-end results: what each change is,
why it was made, why it keeps the guarantee, and what it measured before and after. Commits are in
Commits in the original research repository: 3719380 (H.5, H.6 prototype), effc3ef (H.6, H.7), de674e4 and 2f29fd9 (H.9). The negative results
(families, profile and anchor majorants) are in `part_h_wallclock_sections.md`, H.6 to H.8.

## 0. The goal and how it is measured

**Goal.** Speed up AC contingency analysis by excluding contingencies, with full confidence that nothing
important was excluded. The method is useful only if

  setup + screening + AC solves of the contingencies not excluded < AC solves of every contingency.

**Measurement** (`paper3_ac_screening/scripts/h9_endtoend.py`).
- *Brute force:* a float64 sparse Newton solve of every N-1 and N-1-1 contingency (mismatch 1e-8, at most 30
  iterations). A contingency *needs study* when Newton fails or a PQ voltage leaves the N-1-calibrated band
  (`acadjust.ac_vband`).
- *Screened:* setup, then the screening tiers, then Newton on what is left. A contingency is *excluded* only
  when a tier proves its AC solution exists and every PQ voltage interval lies inside the band.
- *Safety check:* every excluded contingency must be secure in the brute-force run. The count of exclusions that
  are not is reported, and it has been 0 in every run.
- *Fairness:* both methods run on one core (`OMP_NUM_THREADS=1`), and times are process CPU seconds. The
  earlier per-pair tables (H.1) let the screen's BLAS use 16 threads while Newton used one, which favoured the
  screen.
- *Load:* other programs were using the CPU during some runs (about 59% machine load at one point), so absolute
  times vary between runs (brute force on IEEE 118: 149 to 218 s). The *ratio within a run* is the reliable
  number, and it is what the tables report.

**What changed in the measure versus what changed in the code.** The measure was fixed before the code changes
below. IEEE 118 under the same benchmark went 0.73× → 1.77× → 2.89× as the code changed, with the same 83.2%
of pairs excluded each time. So the speed-up is in the code, not in the bookkeeping.

## 1. Why the screen was slow (diagnosis)

Profiling PEGASE 1354 at λ 1.0 (H.5) gave the diagnosis:

| Part | Cost | Cause |
|---|---|---|
| Scan | 97 ms per pair | About half was the curvature bound `rhat`, evaluated about 138 times per batch. |
| Dense direct test | 590 ms per missed pair | 85% was `_PairOp._parts`. The chunk-size formula gave one pair per batch, so every product was a memory-bound matrix-vector pass over four dense nc × nvar matrices, about 34 times per pair. |

- *The base operator G0 = |E J0⁻¹| is not sparse.* On PEGASE the largest 256 of 2,447 entries per row hold only
  69% of the row's mass, so a sparse-plus-tail majorant was ruled out.
- *Batched, one product costs 0.52 ms per pair on one core.* At about 34 products per pair, that is a floor of
  about 18 ms, roughly one Newton solve.
- *Conclusion:* the cost per pair is (number of operator applications) × (cost of one application). Both factors
  had large slack. Each change below attacks one of them.

## 2. The rigor principle that makes the changes safe

Two kinds of computation are in the test, and they are treated differently:

1. **Search** (Picard iterates, the inflation direction, when to stop iterating, how many box rounds). These only
   *propose* a candidate box t. Any choice is allowed. A poor one can only make a provable pair fail, never make
   an unprovable pair pass.
2. **Proof** (the strict check `up(a + G R̂_B(t)) < t` and `t ≤ B`). It must use rigorous upper bounds on every
   quantity, with floating-point rounding bounded.

Every change below is one of these:
- a change to the search only (§3.1 to §3.3);
- a different evaluation of the *same* exact quantity, with equal results to rounding and the same rounding bound
  (§3.4 to §3.6);
- a *new rigorous upper bound*, proved in the code's docstring and checked numerically against the old
  computation (§3.7 to §3.10).

No change relaxes the proof. The brute-force safety check (0 unsafe exclusions everywhere) is a backstop, not
the source of confidence.

## 3. The changes

The test pairs for each micro-benchmark are noted. IEEE 118 sweeps use 1,500 sampled pairs; PEGASE uses 300
pairs of 30 elements.

### 3.1 Picard stopping tolerance: 1e-6 → 3e-2 (search)

*Reasoning.* The iteration t ← a + G R̂(t) climbs monotonically to the minimal fixed point. The check then inflates
t by 2%, 10% or 50% of the correction along a positive direction. Converging to 1e-6 relative was four orders
tighter than the inflation can use.

*Rigor.* Search only. The check decides.

*Measured* (IEEE 118, block 32 × 64, with 12 Perron steps):

| Tolerance | ms per pair | Applications per pair | Proved |
|---|---|---|---|
| 1e-6 | 8.94 | 33.6 | 83.1% |
| 1e-4 | 8.00 | 30.8 | 83.1% |
| 1e-3 | 8.56 | 29.4 | 83.1% |

Alone it saves little, because the Perron steps dominated (§3.2). Combined with §3.2 (both with 2 Perron steps),
on IEEE 118: 1e-2 gives 3.84 ms and 83.1%, 3e-2 gives 3.55 ms and 83.1%, and 1e-1 gives 3.98 ms and 82.5%.
3e-2 was chosen.

### 3.2 Inflation direction: the last Picard step first, power steps only for failures (search)

*Reasoning.* The strict check inflates t along a direction w. The old code ran 12 power-iteration steps for
w (the Perron vector of the linearized map) for *every* row. Each step costs two operator applications, so 24 of
the roughly 34 applications per pair went into choosing a direction. But Picard iteration is itself a power
iteration on that map: its increment t_{k+1} − t_k aligns with the Perron vector as it converges. So the last
increment gives the direction for free.

*Rule now.* Check with the last Picard increment (normalized, plus 1e-3). For the rows that still fail at every
inflation factor, run `perron = 2` power steps and check again.

*Rigor.* Search only: w is any positive vector, and the check decides.

*Measured.*

| | Before (12 power steps, every row) | After |
|---|---|---|
| IEEE 118 (sweep, block 32 × 64, tolerance 1e-2) | 4 steps: 4.42 ms, 14.6 applications, 83.1% | 2 steps: 3.84 ms, 11.2 applications, 83.1% |

The free direction alone (no power steps), against 2 power steps, at tolerance 1e-2:

| Network | 2 power steps | Free direction only |
|---|---|---|
| IEEE 118 (whole operator) | 1.73 ms, 10.8 applications, 84.6% | 1.36 ms, 7.4 applications, 84.5% |
| ACTIVSg200 | 4.11 ms, 10.5 applications, 57.4% | 3.58 ms, 8.1 applications, 57.4% |
| PEGASE | 23.4 ms, 11.2 applications, 87.7% | 18.9 ms, 8.0 applications, **86.3%** |

The free direction alone loses a little on PEGASE, hence the fallback. With the fallback, at tolerance 3e-2:

| Network | Result |
|---|---|
| IEEE 118 | 1.36 ms, 6.8 applications, 84.6% |
| PEGASE | 17.5 ms, 7.1 applications, 87.7% (full coverage kept) |

Net: about 34 → 7 operator applications per pair.

### 3.3 Box-growth rounds for pairs: 8 → 5 (search)

*Reasoning.* When the iterate leaves the box B, the box grows and the coefficients are recomputed, for up to 8
rounds. Pairs that fail use all 8 rounds, so the cost falls on pairs that end up going to Newton anyway.

*Rigor.* Search only. Fewer rounds can only lose provable pairs, and that was measured.

*Measured.*

| Rounds | ACTIVSg200: ms per pair | ACTIVSg200: proved | IEEE 118: ms per pair | IEEE 118: proved |
|---|---|---|---|---|
| 8 | 9.73 | 55.9% | 5.19 | 84.6% |
| 6 | – | – | 4.93 | 84.6% |
| 5 | 8.18 | 55.9% | 4.61 | 84.6% |
| 4 | 7.24 | 55.9% | – | – |
| 3 | 6.41 | 54.0% (28 pairs lost) | – | – |
| 2 | 4.97 | 40.1% | – | – |

5 was chosen as a margin above the smallest lossless value (4 on ACTIVSg200; 4 was not measured on IEEE 118,
and an earlier profile showed it sometimes uses 5 to 6). The single elements in setup keep 8 rounds
(`box_rounds`); pairs use `pair_rounds`. On ACTIVSg200, failing pairs cost 10.2 ms against 8.7 ms for passing
ones.

### 3.4 Curvature bound `rhat` by blocks (same quantity, evaluated differently)

*Reasoning.* R̂(s) = Σ coef · s_a · s_b was evaluated term by term: about 36·nl terms, two scattered gathers of
72·nl values, and a sparse sum over 36·nl columns. The terms come in 3 × 3 blocks per branch side and part, on
three coordinates (θ_b, own v, third). Evaluating each block's form on the three gathered coordinates (12·nl
gathered values) and summing 4·nl block values per equation does the same arithmetic with far less memory
traffic.

*Rigor.* The same products are summed, in a different order. The bound `up(·, kmax)` covers any order of a sum of
at most kmax − 2 three-factor products, so it still applies.

*Measured* (PEGASE, 50 rows, per-row box coefficients): agreement with the original to 1.6e-15 relative.

| Layout | rhat (ms) |
|---|---|
| Original | 62 |
| Blocks, strided | 45 |
| Blocks, contiguous entry-major layout | 23.6 |

The bilinear form went 92 → 50 ms.

### 3.5 Six coefficients per block instead of nine (same quantity)

*Reasoning.* Each block is symmetric (H_ab = H_ba), so only six entries are distinct: tt, tv, td, vv, vd, dd.
Storing six cuts the per-pair coefficient array from 36·nl to 24·nl and the products from 9 to 6. The
coefficients are read on every evaluation, and the cost was memory-bound.

*Rigor.* An algebraic identity: C_ab x_a y_b + C_ba x_b y_a = C_ab (x_a y_b + x_b y_a) when C is symmetric. The
form is symmetric in X and Y, so the bilinear form is 2 × the form.

*Measured* against the original module, in three configurations (difference form without shift, terminal form
with PSD shift, difference form with shift):
- agreement to at most 1.9e-15 relative on IEEE 39 and PEGASE;
- batched coefficients bit-for-bit equal to per-box ones.

PEGASE (40 rows), original against compact:

| Configuration | rhat (ms) | bilinear (ms) |
|---|---|---|
| Difference form, no shift | 56.7 → 16.2 | 85.5 → 27.7 |
| Terminal form, PSD shift | 70.4 → 26.1 | 78.5 → 30.6 |

Skipping the presence mask when the input is finite (absent slots already have zero coefficients) brought the
difference-form `rhat` to 11.5 ms and its bilinear form to 19.3 ms. That is **about 4× faster than the original**.

### 3.6 Box coefficients for a batch of boxes (`term_coefs`; same quantity)

*Reasoning.* The coefficients depend on the box B and were recomputed per pair per box round with a Python loop
(4,361 calls on IEEE 118). The interval Hessian bounds (`Polar.branch_hessian`) are elementwise, so they
broadcast over a batch of boxes.

*Rigor.* Identical arithmetic. *Measured:* bit-for-bit equal; 40 boxes 17 → 3 ms (IEEE 39), 20 → 10 ms (IEEE 118).

### 3.7 Exact cancellation only on a local block (new rigorous bound, H.5)

*Reasoning.* The dense pair test formed the whole |M0 + F^s N⁻¹ W^s| (nc × nvar) per pair, one pair at a time. That
keeps the cancellation between the base operator and the outage's low-rank correction. Without it (factored
form), coverage drops. The hypothesis was that the cancellation matters only near the outage.

*New bound.* On a block (the mr rows with the largest |F^s|, the mc columns with the largest |W^s|) the exact
|P| is kept. Elsewhere the entrywise triangle inequality |P| ≤ |M0| + |F^s||N⁻¹||W^s| holds. Pairs are batched,
so the shared products are matrix-matrix.

*Measured* (PEGASE, 65 pairs the scan misses):

| Operator | ms per pair | Proved (of missed) | Median bound / full dense |
|---|---|---|---|
| Full dense (before) | 448 | 64.6% | 1 |
| Block 0 × 0 (no cancellation) | 114 | 44.6% | 1.16 |
| Block 64 × 128 | 113 | 64.6% | 1.017 |
| Block 128 × 256 | 126 | 64.6% | 1.006 |
| Block 512 × 512 | 180 | 64.6% | 1.004 |

*Size rule.* On IEEE 118, block 128 × 256 cost 16.3 ms and the whole operator 11.6 ms (both 84.6%), so `"auto"`
keeps the whole operator while nc × nvar ≤ 2e5 and uses 64 × 128 above. After the other changes, the 32 × 64
block on IEEE 118 cost 3.84 ms but proved only 83.1%, against 84.6% for the whole operator at 5.0 ms. The
whole operator was kept.

*Vectorizing the block rows* (no Python loop per pair) helped small blocks (IEEE 118, 32 × 64: 10.4 → 9.4 ms) and
hurt large ones (128 × 256: 13.0 → 16.3 ms, from gathering large blocks). It was kept, with the size rule above.

### 3.8 The second dense product removed: exc0 V from |M0| V (new rigorous bound)

*Reasoning.* Each application computed two dense products, |M0| V and exc0 V, where exc0 is the Lemma R1 excess of
G0 over |M0|. By construction G0 = up(|M0| + r0 ẑ Erowᵀ), a rank-one term plus rounding.

*Bound.* Each of the five roundings in forming G0 and exc0 adds a few units, giving
exc0 ≤ γ32 |M0| + (1 + γ64) r0 Erow ẑᵀ entrywise. So exc0 V ≤ γ32 |M0| V + (1 + γ64) r0 Erow (ẑ · V), which costs
O(nc + nvar) once |M0| V is known.

*Checked:* the entrywise bound held on IEEE 39 and 118. At the derivation's tighter constants (γ16, 1 + γ32), the
largest ratio was 1 − 1.6e-15, the expected few units of roundoff where |M0| ≈ 0. The code uses γ32 and 1 + γ64
for 2× headroom. The fast e0 was never below exc0 V. *Effect:* one of two dense products per application.

### 3.9 The dense product in float32 (new rigorous bound)

*Reasoning.* After §3.1 to §3.8, the one remaining dense product |M0| V (12.4 million multiply-adds per row on
PEGASE) was the largest cost. It is memory-bound, and float32 halves the traffic.

*Bound.* All inputs are nonnegative. With A32 = |M0| rounded *up* to float32, V32 = V rounded up, and float32
accumulation in any order, fl32(A32 V32) ≤ (1 + γ32_n) A32 V32 with γ32_n = n u32 / (1 − n u32) and u32 = 2⁻²⁴. So
(1 + 2γ32_{nvar+2})(1 + 2u) · fl32(A32 V32) ≥ |M0| V. On PEGASE (nvar = 2,447) the inflation is about 1.5e-4
relative, negligible against the 2% check inflation. It is used only above nc × nvar = 2e5.

*Checked* (PEGASE, 64 random rows across 8 orders of magnitude, 30% zeros): never below the float64 product; at
most 1.00029× it; 31.2 against 62.5 ms. Coverage of the direct test was unchanged (87.7%).

### 3.10 The pair's linear step from per-element tables (new rigorous bound)

*Reasoning.* Each pair's linear prediction did three dense products on q_p = q_k + q_j and its uncertainty dq_p:
- the signed centre M0 q_p;
- |M0||q_p| for the rounding term;
- |M0| dq_p.

All three split over the two elements.

*Bound.* M0 q_p = M0 q_k + M0 q_j, by linearity (one more rounding, inside the γ_(nvar+24) already budgeted).
|M0||q_p| ≤ |M0||q_k| + |M0||q_j| by the triangle inequality, and the same for dq. The per-element vectors are
tabled once in `_direct_tables`.

*Checked:* centres consistent (|y1 − y2| ≤ ι1 + ι2 for every pair). Radii equal the direct ones to at most
1 + 8e-5 (IEEE 118) and 1 + 1.3e-7 (PEGASE). Soundness against Newton: worst error-to-bound ratio 0.957 (IEEE
118) and 0.952 (PEGASE). PEGASE direct test after this change: 16.5 ms per pair.

### 3.11 Pure engineering (no change to any computed value)

| Change | Effect |
|---|---|
| Absolute values and differences of each pair's factors formed once at construction, not per application; five low-rank products folded into three (`_PairOp`) | Family-test profile: `mv` 25 → 17 s |
| Per-pair factor gathers cached while the active rows don't change (the Picard loop asks for the same rows on many consecutive steps) | PEGASE: 24.4 → 22.6 ms per pair |
| Dense test batched across pairs (the old chunk formula gave 1) | Shared products become matrix-matrix |

## 4. End-to-end results, before and after

Each row is one run of `h9_endtoend.py`. Brute force and the screen are measured in the same run. Pipeline:
setup, then the direct test, then Newton on what is left. 0 unsafe exclusions in every run.

| Network, λ | Contingencies | Code | Screened total | Brute force | Speed-up | Pairs excluded |
|---|---|---|---|---|---|---|
| IEEE 118, 1.0 | 177 + 15,502 | before §3.1 to §3.6, §3.8 to §3.10 | 259.3 s | 190.5 s | 0.73× | 83.3% |
| | | after §3.1, §3.2 (12 → 2 steps), §3.6, §3.7 sizing (de674e4) | 122.9 s | 217.5 s | **1.77×** | 83.2% |
| | | after all (2f29fd9) | 51.5 s | 149.0 s | **2.89×** | 83.2% |
| IEEE 118, 0.8 | same | de674e4 | 100.9 s | 217.0 s | **2.15×** | 91.0% |
| | | after all (2f29fd9) | 35.9 s | 143.1 s | **3.98×** | 91.0% |
| IEEE 118, 1.2 (17% of pairs need study) | same | de674e4 | 188.7 s | 226.4 s | **1.20×** | 63.9% |
| | | after all (2f29fd9) | 83.0 s | 149.1 s | **1.80×** | 63.9% |
| ACTIVSg200, 1.0 | 173 + 14,723 | de674e4 | 234.7 s | 240.1 s | 1.02× | 55.4% |
| | | + §3.3, §3.5 | 132.9 s | 174.9 s | **1.32×** | 55.4% |
| | | after all | 120.1 s | 161.6 s | **1.35×** | 55.5% |
| PEGASE 1354, 1.0 (100 of 1,430 elements) | 100 + 4,946 | de674e4 | 535.5 s | 180.9 s | 0.34× (projected full network 0.51×) | 80.8% |
| | | + §3.3, §3.5 | 240.0 s | 110.7 s | 0.46× (projected 0.66×) | 80.8% |
| | | after all (2f29fd9) | 184.6 s | 114.5 s | 0.62× (projected full network **1.02×**) | 80.8% |

How the direct test's cost per pair moved against Newton:

| Network | Before | After | Newton |
|---|---|---|---|
| IEEE 118 | 14 ms | 1.3 ms | 9.5–14 ms |
| ACTIVSg200 | 7.1 ms | 2.4 ms | 11–16 ms |
| PEGASE | 61.5 ms | 16.8 ms (end to end) | 22–36 ms |

*The PEGASE projection.* With sampled elements, setup (0.77–1.9 s per element) is spread over few pairs. A full
study spreads it over about N/2 partners per element (about 7% of the total on PEGASE). The projection uses
setup × N plus N²/2 pairs at the measured rates.

## 5. What limits each network now

- *IEEE 118:* the screen costs about a tenth of brute force. The rest is Newton on the 17% of pairs left. The
  speed-up is bounded by coverage: about 1 / (0.17 + screen share).
- *ACTIVSg200:* the screen is cheap (2.4 ms per pair against 11 ms for Newton), but it proves only 55.5%, so 45% of
  pairs still go to Newton. Coverage is the lever, which means tightening the proof itself (the box caps, the
  curvature bound, the linear term).
- *PEGASE:* both factors still matter. In the final end-to-end run the direct test cost 16.8 ms per pair against
  22.7 ms for Newton (0.74 of a solve), and the full-network projection is break-even (1.02×). One dense product per application remains (O(n²) per application against Newton's roughly
  O(n)), so larger networks will need either fewer applications or a cheaper operator; see H.8.

## 6. Reproducing

```
uv run python paper3_ac_screening/scripts/h9_endtoend.py case118 pipes=direct
uv run python paper3_ac_screening/scripts/h9_endtoend.py case_illinois200 pipes=direct
uv run python paper3_ac_screening/scripts/h9_endtoend.py case1354pegase n_el=100 pipes=direct
uv run python paper3_ac_screening/scripts/h9_endtoend.py case118 lam=0.8 pipes=direct
```

Results go to `paper3_ac_screening/results/h9_endtoend_<case>_<lam>.json`. The micro-benchmarks behind §3 were scratch scripts
(tolerance and Perron sweeps, box rounds, block sizes, float32 and table checks); their numbers are recorded here.
The checks that matter for rigor are covered by the test suite (32 screening tests pass at 2f29fd9) and by the
brute-force safety check in every end-to-end run.

## 7. H.15: the setup on PEGASE (2026-11-30)

*The question.* On the PEGASE 1354 sample the setup (the per-element tables) took 76.8 of the 184.6 s, 0.77 s per
element against 0.012 s on IEEE 118 and 0.032 s on ACTIVSg200. Is the base operator `G0 = |E J0^-1|` denser on
PEGASE?

*It is not.* Measured per row of `|E J0^-1|` (base, branch rows / voltage rows):

| Network | Columns | Entries for 90% of a row's mass | For 99% | Participation ratio |
|---|---|---|---|---|
| IEEE 118 | 181 | 36 (20%) / 7 (4%) | 92 (51%) / 41 (23%) | 21 / 4 |
| ACTIVSg200 | 361 | 111 (31%) / 150 (42%) | 226 (63%) / 307 (85%) | 45 / 58 |
| PEGASE 1354 | 2,447 | 241 (10%) / 224 (9%) | 1,012 (41%) / 979 (40%) | 35 / 29 |

Relative to its size PEGASE's operator is the most concentrated of the three, and a row has about the same number
of effective entries (participation ratio `(Σ|g|)² / Σg²`) as on the smaller networks. What PEGASE has is a long
tail: the last 10% of a row's mass is spread over about 2,200 entries. That is the physics of a meshed network (the
sensitivity of a branch flow or a voltage to an injection falls off slowly with electrical distance), and a rigorous
bound cannot drop it. The cost was not density but how the setup used the operator: every element formed its own
dense `|E J_o^-1|` (nc × nvar, 5,076 × 2,447 on PEGASE) and ran its fixed points as matrix-vector products with it.

*Where the setup time went* (one core, 10 PEGASE elements, cProfile): 62% in those products (about 107 per
element, 6 ms each, memory-bound), of which about 70% were the 30 power steps of the strict check, run for every
element on every box round. Forming `J_o^-1` and `|E J_o^-1|`: about 10%.

*Changes.* Both keep every bound rigorous; the strict super-solution check decides, as before.
1. **The single fixed points through the factored pair operator** (`APriori(single_op="auto")`, on when
   `nc × nvar > 2e5`, the rule of the H.5 block). `_gdense` and `_ninv` take one element as well as a pair (the
   element's own `K_oo`; the `r0` term of its diagonal block). The operator bounds `|E J_o^-1|` of the exact model
   (the shared `|M0|` product in float32, the rank-R correction, exact cancellation on a 64 × 128 block), so no
   dense matrix per element and no radius term for a computed inverse. The linear step still forms `J_o^-1` per
   element (small chunks); the fixed points then run in batches of up to 256 elements, so the `|M0|` product is a
   matrix-matrix product.
2. **The strict check only where it can count** (`_fixed`, every network). An element is self-screening only if its
   Picard iteration converged, so rows that diverged or left their box are no longer checked (30 power steps and
   three checks each before). Converged rows try the last Picard increment first at the smallest inflation (as the
   pair test does, H.9 #2), and take the 30 power steps only if that fails. Accepting the Picard direction at larger
   inflations was tried and dropped: it is cheaper but can give looser single bounds.

*Micro-benchmark* (30 PEGASE elements, one core): 1.10 → 0.25 s per element; self-screening elements 12 (global box)
and 17 (own box) before and after; single bounds where both prove: median ratio new / old 1.001.

*End to end* (`h9_endtoend.py pipes=direct`, the three networks run at the same time on one core each, so absolute
times are about 10–20% above the earlier runs; `paper3_ac_screening/results/h9_endtoend_<case>_1.0_h15.json`):

| Network | Setup per element | Setup share | Pairs excluded | Unsafe exclusions | Speed-up (earlier run) |
|---|---|---|---|---|---|
| IEEE 118 | 12 → 5 ms | 4% → 2% | 83.2% (same) | 0 | 3.17× (2.89×) |
| ACTIVSg200 | 32 → 20 ms | 5% → 3% | 55.5% (same) | 0 | 1.44× (1.35×) |
| PEGASE 1354, 100 elements | 768 → 303 ms | 42% → 21% | 80.8% (same) | 0 | 0.87× (0.62×); projected full network 1.08× (1.02×) |

*What is left on PEGASE.* The pair test was not changed: 18.0 ms per pair against 25.1 ms for Newton in this run
(16.8 / 22.7 before), the same ratio. On the full network (about 1M pairs) setup is now about 7 min of about 6.6 h,
so the per-pair cost decides it. The linear step of the setup still forms a dense `J_o^-1` per element (about
0.13 s per element on PEGASE); with the factored operator's linear step (`_PairOp.linear`) it would not need to.

## 8. H.16: the pair test on PEGASE (2026-12-01)

*Where a pair's time goes* (PEGASE 1354, 1,000 of the sampled pairs, one core, `pair_direct`, 16.9 ms per pair,
91.5% proved):

| Step | Share |
|---|---|
| the shared `|M0|` product | 20% |
| the curvature bound `rhat` | 15% |
| box coefficients | 11% |
| low-rank factor products | 11% |
| building the block operators | 9% |
| gathers | 7% |
| interval Hessians | 6% |
| bookkeeping | the rest |

That is about 6.4 operator applications per pair at about 1.5 ms each, plus about 5 ms per pair of fixed work.

*What the pairs look like on an unstressed network.*
- 97 of the 100 sampled elements prove in their own box, and 94% of pairs have both elements proved.
- The coupling `c` is below 0.1 for 99% of pairs.
- The direct test nevertheless started every pair from its linear part, grew the box over up to five rounds (round 1
  proved 45% of its pairs, round 2 60% of the rest, round 5 nothing), and iterated from below in each.

*Change* (`APriori(pair_start="singles")`, the default, on every network).
- Where both elements proved in their own box, the pair's box starts at `kappa (t~^k + t~^j) + floor`. It is at least
  the box from the linear part.
- Its Picard iteration starts at `t~^k + t~^j`, the sum of the two single fixed points, clipped to `[a, B]`.
- Only the start changes. The iteration and the strict check are those of H.9, so every proof is as before.
- Round 1 now proves 92% of its pairs, and applications per pair drop from 6.4 to 4.9.

*Tried and dropped.*
- *A one-shot check at the singles' sum* (no Picard step), inflated uniformly by 5% or 25%, proves nothing. Some
  coordinates are purely quadratic (`a ~ 0`), so the left side grows like `(1 + f)^2` and the right like `1 + f`.
  With the additive inflation of the H.9 check (0.02, 0.1 and 0.5 along the remainder's shape), about half the pairs
  pass. But three tries cost as much as the warm iteration. The sum of the singles is about 4–5% below the pair's
  fixed point in some coordinate (the interaction of the two outages), so one Picard step is still needed.
- *Smaller cancellation blocks* (8 × 16 and 1 × 1 instead of 64 × 128) lower coverage from 93.9% to 83.5% and 80.8%,
  and are slower, because more pairs go to later rounds. The cancellation that matters is each outage's own
  correction near itself, so it is needed even for distant pairs.

*Per-pair micro-benchmark* (pair test only):

| Network | Before | After |
|---|---|---|
| PEGASE 1354 | 16.3 ms, 91.5% proved | 13.0 ms, 93.9% proved (bounds: median ratio 1.000) |
| IEEE 118 | 1.56 ms, 83.1% | 1.36 ms, 83.0% |
| ACTIVSg200 | 2.27 ms, 58.2% | 2.09 ms, 58.6% |

*End to end* (`h9_endtoend.py pipes=direct`; the three networks at once, one core each, after H.15;
`paper3_ac_screening/results/h9_endtoend_<case>_1.0_h16.json`):

| Network | Test per pair (ratio to Newton) | Pairs excluded | Unsafe exclusions | Speed-up (H.15 run) |
|---|---|---|---|---|
| IEEE 118 | 1.16 ms (0.10) | 83.2% | 0 | 3.42× (3.17×) |
| ACTIVSg200 | 2.49 ms (0.19) | 55.8% | 0 | 1.46× (1.44×) |
| PEGASE 1354, 100 elements | 14.5 ms (0.57, was 0.72) | 80.8% | 0 | 0.99× (0.87×); projected full network 1.28× (1.08×) |

*Since H.9* (commit 2f29fd9) on PEGASE:
- setup went from 768 to 310 ms per element;
- the test went from 16.8 to 14.5 ms per pair, from 0.74 to 0.57 of a Newton solve;
- the sample went from 0.62× to 0.99×, and the projected full network from 1.02× to 1.28×.

*What is left, and what it would take.*
- A pair still costs about 4.9 applications of an operator whose cost grows like n², plus about 5 ms of fixed work.
  The sparse Newton solve it replaces grows roughly like n.
- Tuning (batching, starts, blocks) has moved the constant by about 2× in total. It does not change the growth.
- On an unstressed network, the pair's fixed point is the sum of the two singles plus an interaction of a few
  percent. This sharpens H.8's conclusion.
- A test that pays on networks of PEGASE size and up would bound that interaction from per-element tables:
  - `G0 Rhat(t~^o)` tabled once per element;
  - the cross term `2 Q(t~^k, t~^j)` bounded without a dense product;
  - the Woodbury part as low rank.

  It would then check one strict inequality per pair, with no per-pair iteration on the dense operator. That is O(n)
  per pair.
- Whether its cross-term bound is tight enough is the open question. The interaction of 4–5% measured here is the
  margin it has to fit in.

## 9. H.17: the generality check, what H.9 cost, and the two ends of the trade (2026-12-01)

*The check.*
- H.15 and H.16 were rerun through the generality sweep: 11 networks × 7 cells, tagged `_h16`, against the stored
  sweep results.
- Soundness held everywhere: 0 violations, 0 Newton failures on screened-out pairs, worst ratio 0.99.
- Every network was 1.5–6.5× faster.
- Coverage changed by −2.4 to +2.3 points per cell. ACTIVSg200, IEEE 300, IEEE 30 and ACTIVSg2000 lost a little.

*The cause was older: H.9.*
- The stored results of most networks date from before H.9 (a9bc263, Nov 27).
- The sweep sample was run at a9bc263, at H.9's final commit (2f29fd9) and just before H.15 (49e3747):
  - IEEE 30: 77.40% → 76.96% → 76.96%;
  - ACTIVSg200: 57.80% → 56.40% → 56.40%, with the direct test 152 s → 10 s.
- So H.9 traded 0.4–1.4 points of coverage for a 15× faster test. It had been checked on only three networks. H.15
  and H.16 recovered part of it: 77.10% and 56.67%.

*Which part of H.9* (one setting restored at a time, on the current code):
- *IEEE 30:* the search tolerance alone (3e-2 → 1e-6) restores 77.40%.
- *ACTIVSg200:*
  - the three search settings together restore 8 of the 37 lost pairs;
  - keeping the whole operator exact instead of the 64 × 128 block restores the rest (57.85%).
- *The block rule had a cliff.* It switched from the whole operator to 64 × 128 at `nc × nvar = 2e5`, and ACTIVSg200
  (2.35e5) sits just above it.
- *ACTIVSg2000 at λ 1.2* (sample of 1,000 pairs): blocks of 64 × 128, 256 × 512 and 1024 × 1024 prove 61.3%,
  63.2% and 63.3% (the stored result: 63.3%).
- *Elsewhere:* on PEGASE 1354 a 644 × 310 block gains 0.1 point for 63% more time.
- How much exact cancellation a pair needs is not a function of network size.

*Tried, to win coverage back.*
- *One block budget for every network* (2e5 entries, shaped like the operator): coverage recovered, but the gathered
  blocks are 3–4× slower than the whole operator on mid-size networks.
- *A whole-operator limit of 1e6 entries:* recovers ACTIVSg200 and IEEE 300 at 1.7× the test time.
- *A ladder* (64 × 128, then 256 × 512, then 1024 × 2048, for the pairs that fail):
  - coverage back to the tight end's;
  - IEEE 300: 13 → 106 s. Level 2 took 2,484 pairs and proved 44 (26 s); level 3 took 2,440 and proved 4 (66 s);
  - PEGASE 1354: 12.9 → 23.8 ms per pair for +0.2 points;
  - ACTIVSg2000 at λ 1.2: 35 → 157 ms per pair for +1.4 points.
- *Escalating only "near" pairs* (whose iteration ended inside the box) does not help. Of the pairs a larger block
  proves, 1 of 49 (IEEE 300) and 0 of 39 (ACTIVSg200) were near at the first level. (A first probe said 48 of 48;
  it had counted the larger block's own rounds.)
- *A second search pass at the tight settings*, for pairs the first pass did not prove: +0.1–0.4 points, slightly
  slower overall. It was removed after the runs below; their files are tagged `_retry`.
- *Singles.* The check change of H.15 shifts box refinement slightly. One IEEE 300 element (67) now overshoots to the
  cap instead of settling in a box of 0.09. Accepting the Picard direction only where it fits the box, and
  batching the single operators, did not bring it back.

*Decision* (with the user): wall clock decides, not coverage.
- A pair that is not proved is solved by Newton. The study's answer does not change; only its time does.
- So the ladder, the near rule, the budget block and the second pass were all dropped.
- The test keeps two named ends, `APriori(profile=...)`:
  - `"fast"`, the default: unchanged from H.16;
  - `"tight"`: the whole operator exact, tolerance 1e-6, 12 power steps, 8 rounds; the most the method proves.
- `whole_max` is exposed, to change only the size limit of the whole operator.
- The two ends and every device between them are written up in `paper3_ac_screening/docs/07_accuracy_and_speed.md`.

*The two ends, measured* (`h9_endtoend.py pipes=direct ap=...`, four runs at a time, one core each;
`paper3_ac_screening/results/h9_endtoend_<case>_1.0_h17_<variant>.json`; PEGASE tight on 40 elements, file tag `_n40`):

| Network | fast | + second pass | whole operator to 1e6 | tight |
|---|---|---|---|---|
| IEEE 39 | 26.2%, 1.23× | 27.1%, 1.25× | 26.2%, 1.21× | 27.1%, 1.22× |
| IEEE 118 | 83.20%, 2.94× | 83.31%, 2.92× | 83.20%, 2.95× | 83.31%, 2.48× |
| ACTIVSg200 | 55.8%, 1.38× | 56.2%, 1.34× | 57.2%, 1.23× | 57.3%, 1.06× |
| PEGASE 1354, 100 el. | 80.79%, 0.96× (proj. 1.30×) | 80.79%, 0.96× | (= fast) | — |
| PEGASE 1354, 40 el. | 80.5%, 14 ms/pair, 0.76× (proj. 1.31×) | — | — | 80.6%, 138 ms/pair, 0.17× |

Unsafe exclusions: 0 in every run.

*An O(n) dense product, measured before building it.*
- *The idea:* replace `|M0| V` by an exact core of `V` (its largest `s` entries) plus a tail bound, either
  `max(tail) × row sums`, or per-cluster maxima on about √nb spectral clusters of the bus graph, angle and magnitude
  apart.
- *IEEE 118:* a 16-entry core loses nothing.
- *PEGASE 1354, row sums:* 32 / 128 / 512 entries prove 51 / 86 / 94% (dense: 94%).
- *PEGASE 1354, clusters:* 32–64 entries prove 75–83%.
- *Cost:* at PEGASE's size an efficient gathered core is no faster than the float32 dense product: 0.29 ms (32
  entries) and 0.54 ms (64) against 0.24 ms per row.
- *So, on networks of this size,* the n² product is not what makes a pair expensive. It is about 1.2 of PEGASE's
  13 ms per pair. The rest is O(n) work with large constants: the curvature bound, the low-rank factors, the block
  operators, the box coefficients.
- A per-pair test that scales has to cut that work, which grows with n, to work that grows with the outage's
  neighbourhood. Removing the dense product alone does not.
