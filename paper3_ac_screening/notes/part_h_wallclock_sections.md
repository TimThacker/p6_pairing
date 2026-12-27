# Part H: wall clock against brute force, a proof after the solve, and breaker-to-breaker sections (2026-11-28)

Three questions:
1. Does the AC screening test (Parts C/F/G) beat a brute-force Newton solve of every pair in wall clock?
2. If not, is there a better way to get the same guarantee?
3. Utilities define N-1-1 by breaker-to-breaker sections, and one section can be several series elements in the
   bus-branch model. Do the results hold for those outages?

## H.1 Wall clock, measured

Script `paper3_ac_screening/scripts/h1_wallclock.py` (tables by `h1_summary.py`; data `paper3_ac_screening/results/h1_wallclock_<case>.json`).
Per cell, on sampled non-bridge elements and their non-islanding pairs, with the frozen parameters
`ACVoltageSearch.APRIORI[1]` (difference form, dense direct test):

- the **screen**: single-element setup (amortized over a full N-1-1 of the sampled elements, `2 setup / (n - 1)` per pair),
  the pair scan, and the dense direct test on the pairs the scan misses;
- **Newton**: float64 sparse Newton of the pair from the base point (mismatch 1e-8, `spsolve`/`splu` per iteration);
  its sparse-LU part is reported too, as a floor for any Newton code that factors the Jacobian;
- **C3**: the rigorous pair enclosure from the linear prediction, i.e. a proof per pair without screening;
- **Newton + proof**: Newton, then the post-solve proof of H.3 (factored operator).

One process on a 16-core desktop, numpy/BLAS threads at default. Some runs overlapped with light work in another
process; the IEEE 118 and ACTIVSg200 numbers repeat an earlier run within about 10%.

Milliseconds per pair (`h1_summary.py`). Samples: IEEE 118 and ACTIVSg200 60 elements / 600 pairs / 150 Newton; PEGASE 1354 40 / 300 / 60; ACTIVSg2000 30 / 200 / 40 (λ 1.2 not run). The ACTIVSg2000 sample is smaller than F.17's (150 / 1,000), so its coverage differs from F.17's 77–82%. PEGASE λ 1.2 overlapped with a test run (its Newton time doubled).

| network | λ | Newton (LU part) | screen (screened out) | screen + Newton | Newton + proof (proved) | C3 per pair | screen / (coverage × Newton) |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 0.8 | 8.0 (0.7) | 9.1 (85%) | 10.3 | 12.2 (100%, d) | 12 | 1.3 |
| IEEE 118 | 1.0 | 8.5 (0.7) | 9.5 (82%) | 11.0 | 14.9 (100%, d) | 11 | 1.4 |
| IEEE 118 | 1.2 | 8.6 (0.8) | 10.1 (72%) | 12.5 | 15.9 (91%, d) | 20 | 1.6 |
| ACTIVSg200 | 0.8 | 9.2 (1.4) | 25.6 (60%) | 29.2 | 21.1 (86%, d) | 104 | 4.6 |
| ACTIVSg200 | 1.0 | 9.6 (1.4) | 20.4 (48%) | 25.4 | 22.8 (60%, f) | 42 | 4.5 |
| ACTIVSg200 | 1.2 | 10.5 (1.5) | 20.8 (39%) | 27.2 | 25.0 (44%, f) | 52 | 5.1 |
| PEGASE 1354 | 0.8 | 19.6 (8.9) | 277.6 (96%) | 278.4 | 73.9 (100%, f) | 902 | 14.7 |
| PEGASE 1354 | 1.0 | 20.5 (9.3) | 301.4 (92%) | 303.0 | 138.4 (100%, f) | 1117 | 15.9 |
| PEGASE 1354 | 1.2 | 37.3 (15.9) | 444.1 (83%) | 450.5 | 352.3 (95%, f) | 1864 | 14.4 |
| ACTIVSg2000 | 0.8 | 58.3 (34.6) | 2458.8 (74%) | 2474.2 | 1327.7 (88%, f) | 5071 | 57.4 |
| ACTIVSg2000 | 1.0 | 63.5 (37.9) | 2018.2 (50%) | 2049.9 | 1248.0 (88%, d) | 5231 | 63.6 |

**What the numbers say.**
- The a priori screen is slower than brute-force Newton per pair on every network and at every loading measured.
  It is closest on IEEE 118 at light load, where it costs 1.3× the time it saves. It gets worse with load
  (less is screened out) and with size: it costs 4.5–5× what it saves on ACTIVSg200, about 15× on PEGASE 1354 and
  about 60× on ACTIVSg2000.
- The reason is the cost class. Every pair test applies `|E J_p^-1|`, a dense `nc x nvar` operator: the scan through
  `G0` products, the direct test through the dense pair matrix (F.16), about 20–35 times per pair over 4–6 box rounds.
  That is O(n²) per pair. Newton factors a sparse Jacobian about three times, close to O(n). The gap therefore
  widens with network size. Python overhead is not the cause: the screen's time is in BLAS calls, while Newton's
  is mostly Python, so a compiled Newton (about the LU column) would widen the gap further.
- The iteration count is not the cause either. Counting operator evaluations (`h0_profile.py`, ACTIVSg200 and
  IEEE 118, λ 1.0): 23–34 evaluations per pair over 4.5–6 box rounds; most of the time goes to pairs that fail after
  growing the box to the cap.
- The cheapest scan (scalar element form, `gain="element"`; 0.2–2 ms per pair) is cheaper than Newton but screens
  out almost nothing on the larger networks (0.2–10%), so it saves nothing either.

So the screen is a way to get a **proof**, not a shortcut. Compared with the earlier way of proving each pair (C3
per pair), it is faster from ACTIVSg200 upward (2–4× on ACTIVSg200, 3–4× on PEGASE, 2–2.6× on ACTIVSg2000), and it
leaves the non-screened pairs without a proof.

## H.2 Two alternatives to the box iteration that did not help

- **Closed-form box (`direct_solver="ray"`).** With the box coefficients fixed, `G Rhat_B` is a quadratic form,
  so along a direction `u` the inequality `a + G Rhat_B(a + sigma u) < a + sigma u` is one scalar quadratic per row.
  The direction is the second Picard increment; three evaluations fit the quadratic, one checks it (`APriori._ray`).
  The check is the same strict inequality, so the result is rigorous. It is not faster: the box rounds, not the
  Picard steps, take the time. It also screens out fewer pairs (IEEE 118: 70% against 82%; ACTIVSg200: 29% against
  48%; PEGASE 1354 λ 1.0: 83% against 92%), and on PEGASE it saves 10–25% of the direct test's time. A homogeneous
  ray `t = tau w` fails almost always, since the fixed point is the linear part plus a quadratic correction and not
  a scaled profile. Kept as an option, with `"hybrid"` (ray, then iteration where it misses).
- **A local operator.** Split `Rhat(t)` into its largest `m` entries and a tail bounded per cluster of buses
  (cluster column sums of `G0`), costing `O(nc (m + clusters))` per evaluation. On ACTIVSg200 the tail's bound uses
  up the Lemma's slack hundreds to thousands of times over even at `m = 200` of 376 variables. The remainder vector
  is spread over the whole network (angles move everywhere), so this does not work. Dropped.

## H.3 Newton first, then the proof (`APriori.pair_post`)

The Lemma does not need the linear prediction as its centre. Write `Phi(y) = y^L_p - E J_p^-1 R(y)` (C.7). AC
solutions are exactly the fixed points of `Phi`, and for any computed `x*`:

    y* - Phi(y*) = E J_p^-1 F_p(x*),        y* = E (x* - x_b).

So with `r* = G (|fl F_p(x*)| + dF)` (`G` the pair operator, `dF` the rounding of the mismatch) and the derivative
form of the majorant, `|R(y) - R(y')| <= 2Q_B(t, |y - y'|)` for `|y|, |y'| <= t <= B` (`APriori.rhat_bil`), any `rho`
with

    r* + G 2Q_B(|y*| + rho, rho) < rho,      |y*| + rho <= B,

maps the box `|y - y*| <= rho` into itself, so an AC solution lies within `rho` of the Newton point in every edge
coordinate. `rho` is the Picard iterate from `r*`, which is a linear iteration up to second order because `r*` is
at the residual's size, inflated by 10% and checked. The box is `1.05 |y*| + 1e-7`. Where `rho` does not fit, one
more round uses `|y*| + 2 rho`. There is no factorization at `x*`: the operator is the base-anchored pair operator
of F.13 (factored) or F.16 (dense).

Why it proves more pairs than the a priori test: the condition is the outage contraction factor at the solution
(`|y*|`) being below 1. The a priori test needs that factor below 1 on a box `t >= |y*| + G Rhat(t)` that it must
first find, with growth rounds. The error bars are at the residual's size (median `1e-13` to `5e-12` per unit),
not 1e-3.

Results (`h1_wallclock.py`, same samples as H.1; the "Newton + proof" column above, the faster of the two
operators): IEEE 118 proves 91–100% of pairs, ACTIVSg200 44–86%, PEGASE 1354 95–100%, ACTIVSg2000 88%. It is 1.4–2×
a Newton solve on IEEE 118 and ACTIVSg200, 4–9× on PEGASE (74–352 ms against 280–450 ms for the screen and 0.9–1.9 s
for C3), and about 20× on ACTIVSg2000 (1.2–1.3 s against 2.0–2.5 s for the screen and 5 s for C3). On ACTIVSg2000 the
time goes to the Picard iteration for `rho`, which is slow where the contraction factor is near 1, applied to the
dense 8,000 × 3,600 operator: a Neumann-series or Perron-ratio closed form for `rho` is the obvious next step. On
every sample it proves a superset of the pairs the a priori test screens out (also checked in
`paper3_ac_screening/tests/test_extensions_nonlinear.py::test_pair_post_and_bilinear`).

This is the better approach for a proof-level N-1-1: solve every pair with Newton, then prove each solution with
`pair_post`. It needs no dense inverse or factorization per pair, covers more than screening, and costs less than C3
on every network measured. It costs less than the screen on PEGASE 1354 and ACTIVSg2000, and about the same
(10–30% more or less) on IEEE 118 and ACTIVSg200, where the screen leaves 15–60% of pairs unproved. Pairs it cannot prove are strongly nonlinear (contraction factor at or above 1 with
the base-anchored operator). They need the Newton tier with a factorization at the solution (`CIM.enclose_newton`)
or are reported as not proven.

A priori screening still has a place: it is the only tool that says something before solving. That matters for
the bounding-set search (Part F), which skips evaluations by order statistics; when a decision has to be made
without a solve (a planning screen over many operating points with shared setup); and as a statement about a whole
region of operating conditions rather than one solved point. It is not a wall-clock saving on its own.

## H.4 Breaker-to-breaker sections

**Proposition H1 (two-terminal zone).** Suppose a protection zone's interior buses carry no injection (load,
generation or anything that is not a constant admittance) and the zone meets the rest of the network at two
buses. Then opening the zone acts on the rest of the network exactly as removing one two-port, the Kron reduction
of the zone (Schur complement of the bus admittance matrix on the interior buses):
- *DC:* that two-port is one branch whose reactance is the zone's equivalent. The zone outage is a rank-1 change
  with that branch's PTDF and LODF columns, cycle-space cosines and coupling, so Parts A–B apply to it unchanged.
- *AC:* the two-port is a 2×2 admittance block, so the post-outage Jacobian differs from the base by the same
  rank as for one branch (at most 4 in polar coordinates). The interior buses of an opened zone are de-energized
  and drop out. The interior buses of a zone that stays in service carry voltages given linearly by the boundary
  voltages (`V_i = -Y_ii^-1 Y_ib V_b`), so their bounds follow from the boundary bounds.

Proof: Kron reduction is exact for linear interior elements with zero injection, and the post-outage network is
the reduced network minus the two-port.

**Check** (`paper3_ac_screening/scripts/h2_sections.py`, `p6bound/common/sections.py`). Chosen lines are replaced by three-element
sections: a line segment, a series capacitor (30% compensation), and a line segment, with two interior buses. Each
segment keeps the line's charging, and a shunt reactor at each interior bus cancels the half charging there, so
the Kron reduction is exactly the original line.

| | IEEE 39 (12 sections) | IEEE 118 (20 sections) |
|---|---|---|
| Kron(sectioned Y) − original Y | 1.1e-13 | 4.3e-14 |
| base voltages, max difference | 7e-11 | 1e-10 |
| section pairs screened out (on the reduced network) | 34.5% of 325 | 87.7% of 800 |
| checked against a solve of the **sectioned** network with both zones open | 60, 0 violations, worst ratio 0.78 | 150, 0 violations, worst ratio 0.95 |
| sectioned solve vs equivalent-branch solve, max ΔVm | 8e-11 | 1e-10 |
| model branches / model pairs / utility (section) pairs | 70 / 2,415 / 1,035 | 226 / 25,425 / 17,205 |
| model pairs that are really one section (N-1 events) | 36 | 60 |
| model pairs standing for 60 sampled section pairs | 234 | 186 |
| share of those model pairs screened out | 17.5% | 71.5% |
| model-level verdict agrees with section-level verdict | 65% | 73% |
| screening time, model pairs vs section pairs (same 60) | 3.3 s vs 0.5 s | 20.4 s vs 2.9 s |

**What this means.**
- *The results hold for sections, exactly, after a reduction step.* Screening at section level on the reduced
  network is sound against the true sectioned network. It is also cheaper (7× here) and screens out more than
  screening the model elements.
- *Studying model elements instead is the wrong study.* It has more pairs, about 1.5× the utility count here. It
  calls every pair of two elements of one zone an islanding pair, although each is just that zone's N-1 outage.
  It runs up to 9 model pairs per section pair. Its verdicts are weaker, because the stubs and interior buses add
  coordinates with their own curvature, and they disagree with the section verdict on 27–35% of section pairs.
- *What is not covered yet.*
  - Zones with interior injections (a tapped load or generator without its own breaker) are not Kron-reducible in
    AC. Their outage is the zone's branches plus the loss of that injection, with the dead buses removed. That is a
    higher-rank change: rank 4 per branch plus 2 per dead bus in the Jacobian, a principal submatrix of the
    Woodbury-updated inverse. The Lemma and its rounding hold for any rank, but the code's pair test is written for
    rank 8 (two branches); `_ninv` and the pair factors have to be generalized to rank r. In DC, Part A's low-rank
    element model with injection loss already covers it.
  - Zones with three or more terminals (three-terminal lines) are rank ≤ 2(m−1) in AC (m−1 in DC). They are the
    same generalization.
  - A zone mixing a line and a transformer (no breaker between) reduces to a general 2-port. That is not always a
    MATPOWER branch (tap plus π has four real parameters, a symmetric 2-port six), so the AC element model needs a
    general 2×2 block per element. The theory is unchanged.
  - Stuck-breaker and bus-fault events (P2, P4) open several zones at once. They are the multi-element first
    stages that the node-breaker work in a separate tool already builds (`first_set`); the bounding search over
    those breaker-defined pairs (N2.3) is done for sections (H.11).

## H.5 Engineering the screen toward its floor (commit 3719380)

The target is the one that matters in practice: **screen + Newton on the pairs it leaves < Newton on every pair**,
that is, screen cost per pair < share screened out × one Newton solve. Heavily stressed systems may miss it.

*Where the time went (PEGASE 1354, λ 1.0, profiled).*
- The scan (97 ms per pair): about half was the curvature bound `rhat`, evaluated about 138 times per batch. It was
  not the operator products.
- The dense direct test (590 ms per missed pair): 85% was `_PairOp._parts`. The pairs ran one at a time (the chunk
  size came out as 1), so every product was a memory-bound matrix-vector pass over four dense nc × nvar matrices,
  34 times per pair.
- The base operator G0 = |E J0⁻¹| is not sparse. The largest 256 of 2,447 entries per row hold only 69% of a
  row's mass, so a sparse-plus-tail majorant of it is not viable. Batched, one product costs 0.52 ms per pair on
  one core (0.17 ms on 16). So **34 products per pair cost about 18 ms on one core, about one Newton solve.** That
  is the floor of any test that iterates on the dense operator.

*Changes.*
- `rhat`, `rhat_bil` and `_qxy` are evaluated block by block: a 3 × 3 form per branch side and part on the
  gathered coordinates, in a contiguous entry-major term layout, then one sparse sum per equation. The results
  equal the old term-by-term sums to 1.7e-15 relative (the rounding bound covers any summation order). They are
  2–3× faster.
- The dense pair operator keeps the exact cancellation |M0 + F^s N_c⁻¹ W^s| only on a block of the most exposed
  rows (largest |F^s|) and columns (largest |W^s|). Elsewhere it uses the entrywise bound |M0| + |F^s||N_c⁻¹||W^s|.
  Pairs are batched, so the shared products are matrix-matrix, and G0 is replaced by |M0| + exc0 (one product
  fewer).

  | PEGASE, λ 1.0, 65 missed pairs | ms per missed pair | proved (of missed) | total coverage | median bound / full dense |
  |---|---|---|---|---|
  | full dense (F.16, before) | 448 | 64.6% | 92.3% | 1 |
  | block 0 × 0 (no cancellation) | 114 | 44.6% | 88.0% | 1.16 |
  | block 64 × 128 | 113 | 64.6% | 92.3% | 1.017 |
  | block 128 × 256 (default) | 126 | 64.6% | 92.3% | 1.006 |
  | block 512 × 512 | 180 | 64.6% | 92.3% | 1.004 |

  The cancellation that matters is local to the outage, even though G0 itself is not.

*Where it stands.* PEGASE's screen is now about 66 ms (scan) + 0.22 × 113 ms (direct) ≈ 90 ms per pair, down from
about 230 ms. The target is about 0.92 × 20 ms ≈ 19 ms. Incremental engineering cannot close that gap, because
each pair pays its own box iteration of 30-odd dense products. That is the reason for H.6.

## H.6 One box per family of pairs (`APriori.pair_family`), and the dense product removed

*Idea.* For a first outage k, one box t tests every second outage j of a group at once:
max_j a_kj + G0 R̂_B(t) + max_j F_kj |N_kj⁻¹| W_kj R̂_B(t) < t, with R̂ excluding only branch k. Each pair's
linear term, curvature (it drops branch j too) and operator are at most these, so t is a strict super-solution
for every pair of the family, and each one passes the pair lemma on that box. The dense products are then shared
by the family. A family that fails is halved, down to single pairs (which exclude both branches). With the H.5
block operator per member (`self.dense`), the cancellation is kept as well.

*Also:* the second dense product of every iteration, exc0 V, is gone. G0 = up(|M0| + r0 ẑ Erowᵀ) gives
exc0 ≤ γ32 |M0| + (1 + γ64) r0 Erow ẑᵀ entrywise. Checked on IEEE 39 and 118: the margin is the expected few units
of roundoff where |M0| ≈ 0, and the constants have 2× headroom. So exc0 V costs O(nc + nvar). `_PairOp` precomputes
the absolute values and differences of its factors and folds five low-rank products into three.

*Result (PEGASE 1354, λ 1.0, 80 elements, 6 first elements, 459 pairs; CPU time on one thread).*

| | ms per pair | proved |
|---|---|---|
| Newton | 33.6 | – |
| current tiers (scan, then the H.5 direct test) | 134.6 | 92.2% |
| factored pair test on what the scan misses | 79.2 per missed pair | 76.0% |
| family test alone, fmax 16 | 129.3 | 92.2% |

- The family test is sound: across IEEE 39, IEEE 118 and PEGASE, the worst Newton error to bound ratio is 0.94.
- Families do pass. Size 4 passes 78% and size 16 75%, ordered by size; ordering by location is no better.
- The cost doesn't fall. There are 198 family tests for 459 pairs, and each unprovable pair costs about five
  tests (16, 8, 4, 2, 1). A family that passes still pays about 34 iterations of per-member low-rank work plus a
  dense product.

## H.7 Two majorants of the dense product that did not work

Both are rigorous: for |M0| ≥ 0 and any w > 0, |M0| V ≤ (|M0| w) · maxᵢ(Vᵢ / wᵢ).
- *Element profiles.* w = the curvature of each element's own fixed point (`R_el`), with |M0| w tabled once per
  element, so each iteration costs O(n). It is sound (worst ratio 0.95 on IEEE 118), but too loose: coverage drops
  from 85.7% to 44.0%. The shape of R̂(t) for a pair is not the sum of the two single shapes.
- *Anchors.* w = the pair's own earlier V, re-anchored when the ratio passes 1.02. The ratio is a componentwise
  maximum, and some coordinate always changes by more than 2% per Picard step, so every step was re-anchored.
  There is no reuse.

Both were removed from the code.

## H.8 What this says about the approach

- *The floor.* Any componentwise box proof built on |E J_p⁻¹| pays one nc × nvar product per iteration. With
  about 30 iterations per pair, that is about Newton's cost on PEGASE (18 ms against 20–34 ms on one core), and
  it grows like n² against Newton's roughly n. Batching, families and blocks only move the constant.
- *A sparse proof.* A normwise Kantorovich/Krawczyk proof needs only sparse factorizations: a rigorous lower
  bound on σ_min from a sparse Cholesky, and a Lipschitz constant from the interval Hessians. But it holds only
  near the solution: at the linearization point, β L ‖Δx‖ ≫ 1 for any outage of practical size. So it makes Newton
  + proof cheap (about one extra factorization), not a screen.
- *What can beat brute force.* Per-pair work must be O(n) or less, with no per-pair iteration on a dense
  operator, and the iteration must happen per element (N times, like the N-1 study) instead of per pair. The
  cheap scalar scan already has this form (0.2–8 ms per pair). It pays on IEEE 118 (0.18 ms against 0.48 ms of
  Newton saved per pair) and roughly breaks even elsewhere, because it covers only 0.2–10%. The next step is a
  one-shot vector test from per-element tables:
  - singles t̃ᵏ, t̃ʲ;
  - G0 R̂(t̃ᵒ) and G0 R̂(ζᵒ) tabled per element;
  - the cross term 2Q(t̃ᵏ, t̃ʲ) split by Cauchy–Schwarz onto those tables (PSD shift);
  - the pair's Woodbury part as low rank;
  - one scalar u for the interaction.

  That is O(nc) per pair with no dense product. Under the target (screen + Newton on the rest < Newton on all), a
  0.2–1 ms test pays as soon as it covers 5–10%. The expensive tiers (shaped scan, direct test) should run only
  where they pay, which on networks of PEGASE size and up is nowhere yet.

## H.9 End to end: brute force against screening plus the solves that are left (`paper3_ac_screening/scripts/h9_endtoend.py`)

*The measure.* This is the one that answers the question:
- *brute force:* the AC power flow solved for every N-1 and N-1-1 contingency;
- *screened:* setup, the screening tiers, then the AC solve of every contingency they did not exclude.

A tier *excludes* a contingency only when it proves the AC solution exists and every PQ voltage interval
lies inside the N-1-calibrated band (`acadjust.ac_vband`). Every run checks that no excluded contingency needs
study in the brute-force run: Newton does not converge, or a PQ voltage leaves the band. One core for both, CPU
time of the process; generator Q limits are not modelled in either. Sampled-element runs also project the full
network (setup × N, about N²/2 pairs at the measured rates).

*What made the direct test cheap enough* (each change is rigorous; the strict super-solution check decides):
- *Picard tolerance* 3e-2 (was 1e-6). The iteration only proposes a box.
- *Inflation direction:* the last Picard step first. Picard is a power iteration, so this is close to the Perron
  vector and free. Two power steps run only for rows whose checks fail (was 12 for every row). With the
  tolerance, operator applications fell from about 34 to 7 per pair, with no loss of coverage on IEEE 118,
  ACTIVSg200 or PEGASE.
- *Box rounds for pairs:* 5 (was 8). Same coverage, and failing pairs stop sooner.
- *Coefficients:* the six distinct entries of each symmetric 3 × 3 block (24 nl instead of 36 nl), batched over
  boxes (`term_coefs`, bit-for-bit equal to the per-box version). `rhat` and its bilinear forms equal the
  original to 1e-15 and are about 4× faster on PEGASE.
- *The dense product |M0| V in float32* on rounded-up inputs, inflated by (1 + 2γ32_{nvar+2}), about 1.5e-4
  relative on PEGASE. It is a guaranteed upper bound (checked: never below the float64 product, at most 0.03%
  above) and 2× faster.
- *The pair's linear step from per-element tables:* M0 q_p = M0 q_k + M0 q_j, and |M0||q_p| ≤ |M0||q_k| +
  |M0||q_j|, likewise for dq. That is three dense products fewer per pair; the radii agree with the direct ones
  to 1e-7.
- *Small things:* factor gathers cached while the active rows don't change, the block rows vectorized, and the
  whole operator kept exact when nc × nvar ≤ 2e5.

*Full record.* `part_h9_speedups.md` gives, for each change: the reasoning, why it keeps the guarantee, the
before and after measurements, and the end-to-end results by commit.

*Results (commit 2f29fd9; one core; the voltage band of `ac_vband`; pipeline `direct`).*

| network, loading | contingencies | need study (brute force) | brute force | screen + Newton on the rest | speed-up | pairs excluded | unsafe exclusions |
|---|---|---|---|---|---|---|---|
| IEEE 118, λ 0.8 | 177 N-1, 15,502 N-1-1 (all) | 12 | 143.1 s | 35.9 s | **3.98×** | 91.0% | 0 |
| IEEE 118, λ 1.0 | same | 48 | 149.0 s | 51.5 s | **2.89×** | 83.2% | 0 |
| IEEE 118, λ 1.2 | same | 2,614 | 149.1 s | 83.0 s | **1.80×** | 63.9% | 0 |
| ACTIVSg200, λ 1.0 | 173 N-1, 14,723 N-1-1 (all) | 122 | 161.6 s | 120.1 s | **1.35×** | 55.5% | 0 |
| PEGASE 1354, λ 1.0 | 100 of 1,430 elements: 100 N-1, 4,946 N-1-1 | 5 | 114.5 s | 184.6 s | 0.62× (full network, projected: 1.02×) | 80.8% | 0 |

- *Per pair:* the direct test costs 1.3 ms on IEEE 118 (Newton 9.5), 2.4 on ACTIVSg200 (Newton 11) and 16.8 on
  PEGASE (Newton 22.7).
- *PEGASE:* the sample's setup (0.77 s per element) is spread over 4,946 pairs. In a full study it is about 1 ms
  per pair, hence the projection.
- *What remains:* on ACTIVSg200 it is coverage, since Newton on the 45% the proof can't close is two thirds of
  the total. On PEGASE it is the test's cost, now spread over the float32 product, `rhat`, the low-rank terms,
  the box coefficients and Python overhead (each 1–3 ms per pair).
- *Timing caveat:* another program was using a large share of the CPU during these runs. Brute force and the
  screen are timed in the same run, so the ratios are comparable; absolute times between runs are not.

## H.10 Breaker-to-breaker sections of any rank in the pair test (commit ec13a91)

*Why.* H.4 showed that a two-terminal section with no interior injection reduces exactly to one branch
(Proposition H1). But real sections also contain tapped loads and generators, tees and line-transformer
combinations. Utilities study N-1-1 over sections, not model branches. The pair test assumed one branch per
element (rank ≤ 4, a fixed 8 × 8 pair matrix).

*The general element (`Polar(elements=)`).* An element is a set of branches removed together.
- *Dead buses.* A bus all of whose branches are in the set is isolated by the outage. Its equations become
  θᵢ = θᵢ₀ and |Vᵢ| = |Vᵢ₀|, so the Jacobian stays nonsingular, and its load or generation is lost with the
  section, which is what happens physically. Brute force replaces the same equations (`Polar.newton_outage`,
  `h9_endtoend.py`), and voltage criteria are checked only at live buses.
- *The Jacobian change.* J − J₋ₑ lives on the section's buses: the removed branches' local blocks summed, and on a
  dead bus's rows the base row minus the unit row.
- *Rank and rigor.* A truncated SVD gives U Σ Vᵀ with rank at most twice the number of buses. The local error
  bound adds the summation rounding, the base Jacobian's rounding on dead rows and the SVD residual, as for one
  branch.
- *The released power.* q_e is the sum of the branches' released powers, and zero on dead rows (the new
  equations hold at the base point).
- *Everything downstream is generic in the rank R:* the pair matrix is 2R × 2R. Curvature exclusions and the
  zeroing of removed coordinates expand to each element's branches.
- *Unchanged default.* With no `elements`, there is one element per branch and the code path is the same; all 36
  screening tests pass.

*Checked exactly (IEEE 118; zones through degree-2 buses, some carrying load, and pairs of branches at hubs; ranks
3–5).*
- The post-outage Jacobian equals J − U Σ Vᵀ to 1.6e-13, inside the stated bound.
- The Woodbury inverse equals the direct inverse to 4e-13.
- The linear step equals the first Newton step to 3e-14.
- The direct test proves 266 of 306 zone pairs, all sound against Newton (worst error-to-bound ratio 0.95),
  including a zone that isolates two buses.

Test: `test_zone_elements_exact_and_sound`.

*Sections without breaker data (`h9_endtoend.py zones=tapped`).* Public cases carry no breaker data. So one rule,
the same for every network:
- a bus with exactly two branches, no generation and not the reference is a tap or tee inside a section, so its
  two branches belong to one section, and chains merge;
- every other branch is its own section;
- a section or pair counts when its outage leaves the rest connected (its own dead buses aside) and does not
  isolate the reference bus (`p6bound.common.zones.Sections`; see the correction below).

Radial branches then become sections that lose the bus they feed. With real breaker data, the same code takes
any branch sets (three-terminal lines, line-transformer zones, bus sections).

*End to end, by sections (one core, same benchmark as H.9).*

| Network | Sections (several branches / isolating a bus) | N-1-1 section pairs | Actually need study | Brute force | Screen + Newton on the rest | Speed-up | Pairs excluded | Unsafe exclusions |
|---|---|---|---|---|---|---|---|---|
| IEEE 39 | 33 valid of 35 (11 / 18) | 518 | 64 | 7.3 s | 7.0 s | 1.04× | 11.2% | 0 |
| IEEE 118 | 144 (32 / 37) | 10,292 | 157 | 122.9 s | 34.1 s | **3.61×** | 88.5% | 0 |
| ACTIVSg200 | 189 valid of 190 (31 / 102) | 17,740 | 50 | 240.9 s | 154.5 s | **1.56×** | 73.9% | 0 |

On ACTIVSg200 the section study excludes more (73.9%) than the branch study (55.5%): many of the hard branch
pairs involve radial and tapped branches, which as sections lose their load instead of straining the network.
IEEE 39 at this loading is stressed: 12% of section pairs violate.

*Correction (H.11).* The first version of this table (commit a357849) counted as valid one section on IEEE 39 and
one on ACTIVSg200 whose outage isolates the reference bus (on both networks the reference has one branch), with
all their pairs: 33 pairs on IEEE 39 and 189 on ACTIVSg200. Without a slack bus those outages have no solution in
this model, so brute force marked every one of them "needs study" and the screen never excluded one; the safety
check was unaffected. They are islanding contingencies, outside the pair set as islanding branch pairs are. The
table above is rerun without them (the old figures were 551 pairs and 1.03× on IEEE 39; 17,929 pairs, 240 needing
study and 1.60× on ACTIVSg200). IEEE 118 is unchanged.

## H.11 The bounding-set search over sections (N2.3)

*Why.* H.10 put sections in the pair test, so the screen can exclude section pairs. The planner's deliverable is
the minimum bounding set: for every violated voltage criterion, the pairs that attain its worst value, and the
smallest set of sections that hits all of them (Part F, `ACVoltageSearch`). The search evaluates a pair through
the tiered AC enclosure of the current-injection model (`CIM.enclose_tiers`), which still assumed one branch per
element.

*Sections in the current-injection model (`CIM(elements=)`).* The same element as `Polar(elements=)` (H.10), in
rectangular coordinates:
- *Dead buses.* On a bus the outage isolates, the equations become e_i = e_b,i and f_i = f_b,i, and Q_i = Q_b,i
  at a PV bus (`F(x, Y, dead)`, `jacobian(x, Y, dead)`, `newton(..., dead=)`). The load or generation there is lost.
- *The Jacobian change.* A − A₋ₑ lives on the zone's variables: the branches' admittance stamps summed on live
  rows, and on a dead row the base row minus the unit row. Its truncated SVD gives U Σ Vᵀ (rank up to 10 on IEEE
  118, against 4 for a branch). The local bound `rep` adds the SVD residual, the summation rounding and, on dead
  rows, the computed base Jacobian's error bound dA (those rows are taken from the computed Jacobian). The code
  checks that a dead row reaches no variable outside its zone.
- *The remainder.* In current-injection form the nonlinearity g(x) = conj(S/V) is bus-local, and on a dead row the
  equation is affine, so g ≡ 0 there. The enclosure's majorant N is zeroed on dead rows (`_certify`); that is
  exact, not an approximation. The evaluation-error bound on a dead row is that of fl(x − x_b) (`dPhi`).
- *Chord refreshes.* The bus-local refresh D = J(x_r) − J(x_b) is zeroed on dead rows, since those rows are the
  unit row at every point.
- *When the low-rank tiers apply (`CIM.additive`).* The tiers form the pair's chord inverse from the two elements'
  low-rank terms (Woodbury), so they need A − A_kj = (A − A_k) + (A − A_j). That holds when the branch sets are
  disjoint and no bus is isolated by the pair alone. (A bus whose branches are split between the two sections dies
  only with both; its row in the pair model is the unit row, which neither element's term has.) Pairs that fail
  the check go straight to the Newton tier, which factors the pair's own Jacobian with its dead rows and needs no
  low-rank structure. With the tap rule this did not occur in the 300 IEEE 118 pairs checked; the test builds one
  on purpose.
- *Unchanged default.* With no `elements`, every element is one branch, `additive` is not consulted, and the code
  path is the one before. The IEEE 118 branch search (F-T1) reruns to the same result (22 violated criteria,
  minimum set 18, no mismatch).

*The search (`ACVoltageSearch(elements=)`).* `K`, `J` are section ids. The default pair set is every valid section
pair (`p6bound.common.zones.Sections.pairs`). The per-element tables, keys and streams are those of Part F, sized by the
number of elements. A bus the pair isolates is held at its base voltage, inside the band, in the a priori tests,
the enclosure and the reference alike, so its voltage criteria are never violated by that pair. Its load is lost:
the pairs that isolate buses are listed in `ACVoltageSearch.dead` (loss of load is a separate criterion, not
assessed here). Reactive limits with sections (`qlim=True`) are not implemented and are refused.

*Valid contingencies (`p6bound.common.zones`).* The tap rule of H.10 is now a module (`tapped_sections`, `Sections`).
A section or pair is valid when the network left after removing its branches and dead buses is connected and the
reference bus is not isolated. The reference condition is new (see the correction to H.10).

*Checked exactly (IEEE 118).*
- A − U Σ Vᵀ equals the post-outage Jacobian, dead rows replaced, within `rep` for every section checked (the
  computed difference exceeds `rep` by at most 2.4e-17, the rounding of the comparison itself).
- `enclose_tiers` on 300 section pairs (32 multi-branch sections and a spread of others): all enclosed (204 at the
  first tier, 71 with a refresh, 25 from the post-k base), and every enclosure contains the Newton solution of the
  same outage (worst distance-to-radius ratio 0.38).
- Test `test_cim_zones_exact_and_sound`: the algebra for tapped zones, for the two halves of a tap and for the
  branch to a radial generator (a dead PV bus); the enclosures for additive pairs and for the pair that isolates a
  bus only together (enclosed at the Newton tier).

*F-T1 by sections (`f1_acsearch.py zones=tapped`), against Newton on every section pair (`f0_acref.py
zones=tapped`: float64, tolerance 1e-11 on the mismatch, dead rows replaced).*

| Network | Sections | Section pairs (isolating a bus) | Criteria violated, search / brute | Minimum set, search / brute | Mismatches | Pairs evaluated | Pairs without an enclosure |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 144 | 10,292 (4,633) | 18 / 18 | 14 / 14 | 0 | 1,829 (17.8%) | 1, no AC solution |
| ACTIVSg200 | 190 (189 valid) | 17,740 (14,011) | 98 / 98 | 14 / 14 | 0 | 5,752 (32.4%) | 1, no AC solution |

The branch searches for comparison: IEEE 118, 22 / 22 criteria, minimum set 18 branches, 2,660 of 15,502 pairs
evaluated; ACTIVSg200, 110 / 110, minimum set 25 branches, 6,333 of 14,723 pairs. By sections both networks need
a smaller bounding set (14 sections against 18 and 25 branches): pairs that were distinct as branches are one
section pair, and radial and tapped branches lose their load as sections instead of depressing voltages.
Test `test_search_matches_brute_force_on_sections` repeats F-T1 on a subset with a tightened band.

*Time.* These are search runs, not the H.9 benchmark: 4 BLAS threads, other work on the machine, and the Part F
pipeline (scan tiers, then the CIM tiers at about 70 ms (IEEE 118) and 160 ms (ACTIVSg200) per evaluated pair), not the H.9 direct-test pipeline.
IEEE 118: 225 s in total (setup 9 s, pair scalars 92 s, evaluations 124 s); ACTIVSg200: 1,384 s (94 s, 388 s,
900 s). Newton on every section pair took 118 s and 252 s (two threads, with other runs on the machine). The search is
complete and exact over sections, but on this pipeline it is not faster than brute force (H.12 fixes that). Its two costs are the Part F scan
tiers, which H.9 showed do not pay for themselves in front of the direct test, and the CIM evaluations, which cost
several Newton solves each. Moving the search onto the H.9 pipeline (the direct test only; Newton plus the
post-solve proof of H.3 for the evaluations) is the speed step, left for later as agreed.

## H.12 The bounding-set search on the end-to-end pipeline

*Why.* H.11 made the search complete and exact over sections, but it ran on the Part F pipeline and took longer
than solving every pair (IEEE 118 sections: 225 s against 118 s). The search is useful only under the same rule as
the screen: **search < Newton on every pair**, with full confidence that no excluded pair matters.

*What changed (`ACVoltageSearch(pipeline="direct")`, the default unless reactive limits or Part F tests are asked
for).* The search algorithm (keys in decreasing order, stop at max(L, R), ties) is unchanged. What feeds it is the
H.9 pipeline:
- *Keys.* The dense direct pair test (difference form, `DIRECT`) runs once on every pair. A pair it proves has a
  rigorous interval for every PQ voltage (the pair's linear prediction ± the linear-step error and the proved
  remainder bound, rounded outward), and the interval's upper end is the pair's key for each criterion. The Part F
  scan tiers, the weak stream and the per-pair scalars are not computed: H.9 showed they do not pay for themselves
  in front of the direct test.
- *Pairs without a key* (the direct test fails) are evaluated first, as before.
- *Evaluations* are a sparse Newton solve of the outage (`Polar.newton_outage`, now with a sparse LU and the dead
  rows set by a diagonal mask instead of a row-by-row edit). Two modes:
  - `evaluation="newton"` (default): the pair takes its Newton value as it stands, the standard brute force uses.
    A pair where Newton fails is flagged, as brute force would study it.
  - `evaluation="proof"`: Newton, then the post-solve proof (H.3, `APriori.pair_post`, which now takes sections: the
    outage's branches and the residual on dead rows). Where Newton or the proof fails, the CIM's Newton tier
    (Theorem C2' at the CIM's own Newton solution), then every CIM tier for what it leaves. Using the Newton tier
    first instead of the whole tier sequence cut the fallback on IEEE 118 sections from 22.7 s to 3.4 s for 207
    pairs, all enclosed.
- *What is guaranteed.* Every pair the search does not evaluate is excluded by a rigorous bound in both modes. The
  modes differ only in how the evaluated pairs are solved: as brute force solves them, or with a proof as well.
  The bounding set agrees with brute force in both modes on every network below.

*Results (`f1_acsearch.py ... pipeline=direct brute=1`, one core: `OMP_NUM_THREADS=1`, process CPU time; brute
force is Newton on every pair with the same Newton code, in the same process after the search).*

| Study | Pairs | Direct test proves | Pairs evaluated | Search | Brute force | Speed-up | Criteria violated, search / brute | Minimum set, search / brute | Mismatches |
|---|---|---|---|---|---|---|---|---|---|
| IEEE 118, sections | 10,292 | 89.9% | 1,055 | 31.9 s | 107.1 s | **3.36×** | 18 / 18 | 14 / 14 | 0 |
| IEEE 118, branches | 15,502 | 85.4% | 2,285 | 52.4 s | 163.5 s | **3.12×** | 22 / 22 | 18 / 18 | 0 |
| ACTIVSg200, sections | 17,740 | 74.9% | 4,465 | 142.7 s | 212.8 s | **1.49×** | 98 / 98 | 14 / 14 | 0 |
| ACTIVSg200, branches | 14,723 | 56.2% | 6,449 | 151.3 s | 201.6 s | **1.33×** | 110 / 110 | 25 / 25 | 0 |

The pairs without an enclosure or a Newton solution are the same as brute force's in every run (1, 1, 1 and 6).
Almost every evaluated pair is one the direct test does not prove: the keys of the proved pairs pop only a few
more (IEEE 118 sections: 1,044 unproved, 11 popped).

With `evaluation="proof"` (sections): IEEE 118 44.8 s against 108.0 s (**2.41×**); ACTIVSg200 306.2 s against
210.7 s (0.69×). On ACTIVSg200 the proofs cost 164 s for 4,465 pairs (post-solve proof 115 s; the 1,653 pairs it fails
go to the CIM, 49 s), against 61 s for the Newton solves themselves. So the proof of every evaluated pair does
not pay at that coverage. The proved mode is the one to use when the bounding set itself has to be certified.

*Where the time goes (Newton mode).* IEEE 118 sections: setup 3.0 s, direct test 15.5 s (1.5 ms per pair), Newton
13.3 s. ACTIVSg200 sections: 9.9 s, 70.7 s (4.0 ms per pair), 61.4 s. The direct test's coverage sets the rest:
every unproved pair is a Newton solve. That is the same limit as the screen's (H.9 §8): the speed-up of the search
is close to the screen's (H.10 by sections: 3.61× and 1.56×, against 3.36× and 1.49× here).

*Unchanged.* `pipeline="partf"` is the Part F search as before, and `f1_acsearch.py` without `pipeline=` reproduces
the Part F results. The search tests run under both pipelines.

## H.13 Thermal criteria in the bounding-set search (Part F thermal)

*Why.* Part F decided only the voltage criteria; the planned thermal half (F, "the same construction with the
branch-flow remainder") was open. A planner's N-1-1 study checks branch ratings as well, and the bounding set must
hit the worst pairs of both.

*The criteria.* One per branch m: max(|S_from|, |S_to|) ≤ R_m, with R_m the AC MVA rating of `acadjust.ac_ratings`
(1.25 times the largest N-1 flow at λ = 1, floored at the 25th percentile; ratings exist for IEEE 118 and
ACTIVSg200). A branch in the outage carries no flow. `ACVoltageSearch(thermal=True)`, direct pipeline with Newton
evaluations; the results are keyed `("flow", m)` beside the voltage criteria `(bus, s)`.

*The keys (`ACVoltageSearch._flow_keys`).* The flow of a branch depends only on its end magnitudes a = |V_f|,
b = |V_t| and its angle difference δ = θ_f − θ_t, and all three are edge coordinates that the direct test already
bounds: |y − ŷ| ≤ ι + R on every edge coordinate of a proved pair (`pair_direct(full=True)`). With
z_f = y_ff a + y_ft b e^(−jδ), |S_f| = a |z_f|, so |S_f| ≤ (a_c + r_a)(|z_c| + r_z) for any rigorous radius r_z of z_f
on the box. Two radii are valid, and the key takes the smaller:
- *separate magnitudes:* r_z = |y_ff| r_a + |y_ft| (r_b + b_c min(r_δ, 2));
- *with the magnitude difference d = a − b* (also an edge coordinate, `dsl`): z_f = (y_ff + y_ft e^(−jδ)) a
  − y_ft e^(−jδ) d, so r_z = |y_ff + y_ft e^(−jδ_c)| r_a + |y_ft| (r_δ (a_c + r_a) + r_d + |d_c| r_δ).

S_t is the same with the ends exchanged. Outward rounding: `up(·, 16)`. PV and reference magnitudes are fixed; buses
the pair isolates are held at base. This is Lemma D1 (`criteria_bounds`) in the edge coordinates: `criteria_bounds`
takes a radius on each bus's complex voltage, which the direct test does not give (it bounds angle differences,
not bus angles).

*Why the second radius matters.* The first version had only the separate-magnitude radius. On ACTIVSg200
sections the search then evaluated 13,065 of 17,740 pairs (voltages alone: 4,465) and was slower than brute force
(0.77×). The diagnosis, from Newton on every pair: only 746 pairs overload anything and 770 need study for any reason; the
thermal criteria popped 8,608 proved pairs, of which 288 overload, and near-ties were not the cause (a median of
one pair per violated branch within a key gap of the worst flow). The keys were loose: 86% of the flow radius came
from |y_ff| r_a + |y_ft| r_b. Since y_ff ≈ −y_ft (up to the shunt), the series admittance, up to 320 p.u. on this
network, multiplied each end's voltage radius separately, although the two ends move together. The difference
coordinate keeps that cancellation: the median key gap fell from 0.0055 to 0.0009 p.u. (0.1% of the rating), and
the thermal criteria now add 128 evaluations to the voltage ones.

*Results (`f1_acsearch.py ... pipeline=direct brute=1 thermal=1`, one core; reference: the flows of the same
run's brute-force Newton solves).*

| Study | Branch criteria violated, search / brute | Thermal minimum set, search / brute | All criteria, minimum set | Mismatches | Key below a Newton flow | Pairs evaluated | Search | Brute force | Speed-up |
|---|---|---|---|---|---|---|---|---|---|
| IEEE 118, sections | 136 / 136 of 186 | 60 / 60 | 67 / 67 | 0 | 0 of 9,248 × 186 | 1,109 | 44.4 s | 131.2 s | **2.95×** |
| IEEE 118, branches | 136 / 136 of 186 | 77 / 77 | 88 / 88 | 0 | 0 of 13,235 × 186 | 2,438 | 59.8 s | 185.4 s | **3.10×** |
| ACTIVSg200, sections | 146 / 146 of 245 | 56 / 56 | 61 / 61 | 0 | 0 of 13,283 × 245 | 4,593 | 175.4 s | 289.3 s | **1.65×** |
| ACTIVSg200, branches | 157 / 157 of 245 | 62 / 62 | 78 / 78 | 0 | 0 of 8,275 × 245 | 6,481 | 211.5 s | 236.9 s | **1.12×** |

The voltage criteria in the same runs are those of H.12 (no mismatch). Median key gap over the rating: 0.02–0.03%
on IEEE 118, 0.11–0.16% on ACTIVSg200. Most branches are overloaded by some pair because the ratings are N-1 ratings
(1.25 times the worst N-1 flow); N-1-1 exceeds them often, as in the DC studies. The timings vary with other load on
the machine (IEEE 118 sections ran at 2.75× and 3.51× in two runs before the second radius, whose keys there differ little), so the ratios within a
run are the reliable numbers. Test: `test_thermal_keys_bound_newton_and_search_matches`.

## H.14 P1 and P6 events from breaker topology (N2.3, synthetic node-breaker layouts)

*Why.* TPL-001-5.1 Table 1, note (c): simulate the removal of every element the protection system is expected to
disconnect. With breaker-to-breaker protection, a P1 fault on one circuit or transformer can remove several elements
of the bus-branch model. In a P6 pair, the breakers the first event opened change what the second one isolates, so
the pair can remove more than its two singles. H.10–H.11 had sections from a tap rule on the bus-branch case. Here
the events come from a node-breaker layout through a topology processor, and the question is whether the bounds and
the search still hold exactly. The scope is P1 and P6 (P6: two of circuit, transformer, shunt, DC pole; generator
outages are P1 and P3 only). P2, P4 (stuck breaker) and P5 are out of scope.

*The layout (`p6bound.common.breakers.Layout`).* The public cases have no breaker data, so one fixed rule goes over any
case:
- a bus with one branch is *radial*: one node, no breaker, so the branch's zone takes the bus's load or unit with it
  (a unit-connected generator without a generator breaker);
- a bus with two branches, no generation and not the reference is a *tap*: one node, no breaker (a tapped or
  transformer-terminated line, with its load);
- every other bus is a substation with one position per branch end and one for its injection (load, generation and
  shunts together). The first transformer end shares a position with the first line end when the bus has a
  transformer and two lines and keeps three positions (a line-transformer bank, one zone). Up to six positions form
  a ring; more form a breaker-and-a-half layout.

A *zone* is a set of nodes joined by equipment without a breaker between them. A fault in it opens its boundary
breakers and loses everything in it.

*Events (`Layout.event`).* The topology after the breakers open splits each touched substation's live nodes into
parts.
- A part with one branch end and nothing else leaves that branch open at one end: it is lost, and the loss can
  propagate.
- A part with only the injection loses the injection.

An event is a *branch event* when every bus keeps at most one part with branches and an injection is lost only
with its bus. It is then exactly the outage of its lost branches, with the buses left without branches dead. Those
are the equations of H.10, so the zone Jacobian change, its rank and its rounding apply unchanged. Otherwise it is a
*topology event*: a bus split, or an injection isolated at a live bus.

The P1 element of a zone is the branch set its own event removes. A P6 pair is *additive* when it is a branch event
that removes exactly the disjoint union of its two elements. The search keys additive pairs with the zone bounds.
Every other pair has no key: a topology event, or a branch event that also loses a branch neither single does (a
ring position left between the two faulted ones). The search always evaluates those pairs with their own Newton on
the post-event network (`breakers.solve`, which adds a bus for each extra part) and never excludes them
(`ACVoltageSearch(custom=)`).

*Why the method holds (the argument).*
1. *An additive pair is the zone outage of its two elements.* After topology processing each substation is still
   one bus. The surviving branches are the base's minus the lost ones. The injections lost are those of buses with
   no branch left, which the zone model holds at base (their rows replaced by x = x_b). So the post-event equations
   are those of `Polar.newton_outage([k, j])`. The direct test's Lemma (Proposition F7 with the rank-R zone terms of
   H.10) is a statement about those equations. A pair it proves therefore has its AC solution in the proved box,
   and the key bounds it.
2. *Every other pair is evaluated.* Its key is +∞, so it is in the uncapped set the search evaluates before any
   criterion. An exclusion is never claimed for it.
3. *So the search is exact against brute force with the same evaluations.* Each criterion's stopping rule compares
   rigorous keys with Newton values, as in H.11–H.13.

Point 1 is checked on every pair: the event processor's lost branches and dead buses equal `Polar.outage([k, j])`.
`solve` also agrees with `Polar.newton_outage` on additive pairs (to 1e-14).

*Results (`h14_breakers.py <case> [thermal=1]`, λ = 1, one core, CPU seconds).*

| Network | P1 elements (multi-branch) | P6 pairs: additive / no key | Keyed (direct test) | Evaluated | Voltage violated, search / brute | Voltage minimum set | Thermal violated | Thermal minimum set | All criteria minimum set | Keys below Newton | Search | Brute force | Speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IEEE 39 (voltage only) | 30 (14) | 343 / 24 | 45 | 322 | 27 / 27 of 58 | 9 / 9 | | | | 0 | 5.1 s | 4.4 s | 0.86× |
| IEEE 118 | 131 (37) | 8,385 / 125 | 7,601 | 966 | 19 / 19 of 128 | 13 / 13 | 138 / 138 of 186 | 62 / 62 | 67 / 67 | 0 | 29.1 s | 91.4 s | **3.14×** |
| ACTIVSg200 | 160 (36) | 12,067 / 146 | 8,787 | 3,533 | 101 / 101 of 324 | 20 / 20 | 142 / 142 of 245 | 55 / 55 | 64 / 64 | 0 | 137.4 s | 151.7 s | **1.10×** |

- *No mismatch anywhere.* The violated criteria are the same, every brute-force worst pair is in the search's tie
  set, and the minimum sets are equal. No key is below the Newton value of its pair (7,601 and 8,787 keyed pairs ×
  every PQ voltage and branch flow). The pairs without a Newton solution are the same in both (2 per network) and
  are flagged.
- *The pairs without a key* split as follows: IEEE 118, 81 with an extra branch, 22 isolating an injection and 22
  bus splits; ACTIVSg200, 126 / 9 / 11; IEEE 39, 22 / 2 / 0.
- *A criterion only the node-breaker model has.* On ACTIVSg200, pair (104, 141) splits bus 122, and the part
  without the injection sits at 0.912 p.u., below its limit. The bus-branch model of the same pair cannot show this.
  Both the search and brute force find it, because split pairs are always evaluated.
- *Speed against H.13 (sections by the tap rule).* IEEE 118 is the same (3.14× here, 2.95× there). ACTIVSg200 is
  slower (1.10× against 1.65×). The breaker layout's elements are larger: line-transformer banks, and one zone of
  11 branches. The direct test keys 72% of the pairs, against about 80% with sections, and the search evaluates
  3,533 pairs. IEEE 39 stays below brute force, as by sections (H.10: 1.04×). The direct test proves few of its
  pairs.

*What the layout produces.*

- IEEE 118: 59 rings, 10 breaker-and-a-half, 42 taps, 7 radial; 402 nodes and 377 breakers. 37 of 131 P1
  events remove 2–4 branches, and 37 isolate a bus (its load or unit is lost with it).
- ACTIVSg200: 68 rings, 5 breaker-and-a-half, 55 taps, 72 radial; 449 nodes, 334 breakers. 36 of 160 P1 events
  remove 2–11 branches, and 96 isolate a bus. One P1 event leaves a ring position open at one end, so its element
  is larger than its zone. 3 P1 events island the network and are invalid.
- Processing every pair's switching state takes 4–9 s.

*Not covered.*
- Bus splits and isolated injections get no key, only evaluations. They are 1–2% of the pairs here, so this costs
  little. A key for them would need the split as a low-rank change: a new bus whose tie row x_S' = x_S is released
  (a row replacement, as for dead buses).
- System adjustments between the two P6 events are not simulated. An excluded pair is secure without any
  adjustment, so TPL's allowance for adjustments cannot make an exclusion wrong.
- Subsequent tripping (TPL R3.3.1.1–2: generators below their voltage ride-through, branches past relay
  loadability) and automatic controls (R3.3.2: tap changers, switched shunts) are not simulated.

Test: `paper3_ac_screening/tests/test_breakers.py`.
