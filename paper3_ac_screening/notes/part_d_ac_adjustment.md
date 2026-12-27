# Part D: AC N-1-1 with adjustment, decided by proofs

This note extends the plan in `extensions_plan.md` (since split into `../linear/part_a_b_elements_adjustment.md` and `part_c_ac_formulation.md`). Parts A–C left one combination open: Part B
handles adjustment between the outages, but only in the linear model; Part C encloses AC states rigorously,
but only at a fixed dispatch. Part D joins them. Each first contingency gets one of three
outcomes, and the first two carry a proof:

* **secure**: an adjustment exists, and every post-(k, j) AC state at that adjustment has been
  proven to lie within limits;
* **insecure**: no adjustment in the control set lets every scenario have an AC solution within
  limits; a convex relaxation proves this;
* **undecided**: neither proof was found. These first contingencies are listed with the gap.

No method can promise an empty undecided list on every system at polynomial cost. Deciding AC
feasibility is NP-hard (Bienstock and Verma 2019; Lehmann, Grastien and Van Hentenryck 2016), and
the decision for one first contingency contains an AC feasibility problem. The design goal is
therefore soundness (never call an insecure contingency secure, or the reverse) and, on the test
systems, an empty or small undecided list.

## D.1 Problem

Fix a study case (loading lambda) and a first contingency k. Notation:

* `C`: the contingency set (non-bridge branches, as in Parts A–C).
* `u`: the real-power change at the non-slack generator buses. `U_k = {lo <= u <= hi}` with
  `lo = max(pmin - pg, -r pmax)`, `hi = min(pmax - pg, r pmax)` per unit (ramp fraction `r`),
  summed per bus. The slack absorbs the balance and the change in losses. This is Part B's
  control set: in Part B the slack unit of IEEE 118 has `pmax = 1e9`, so its ramp limit is
  inactive there too.
* Scenarios: `s = k` (after k, at the adjusted dispatch) and `s = (k, j)` for every `j in C \ {k}`.
  `Phi_s(x; u) = 0` are the AC equations of scenario s (rectangular voltages, PV magnitudes held,
  PV reactive output free, slack voltage fixed).
* Criteria `h_chi(x) <= 0`: thermal `|S_m^from|, |S_m^to| <= R_m` for every branch in service;
  PQ-bus voltage `lo_i <= |V_i| <= hi_i` at every PQ bus, with the band of D.1a.

### D.1a Calibrating the criteria from N-1

The ratings `R_m = alpha max(F_m, F_25)` (v8, `alpha = 1.25`) are built from the largest N-1 flow,
so every N-1 state at the base dispatch is within its ratings. The voltage criterion needs the same
property. A fixed band does not have it: on IEEE 118 at the base dispatch, with `[0.95, 1.05]`,
the single outage of branch 14 leaves bus 12 at 0.902 p.u., and the outage of branch 88 (62–63)
leaves bus 62 on a radial spur at 0.9456 p.u. The N-1-1 question is then empty, since every
first contingency is insecure through the partner j = 88 whatever redispatch is used. The first
full test run found exactly this: 8 of 8 first contingencies proved insecure by Theorem D3, with
the same one-scenario witness `(k, 88)` and an infeasibility proof local to buses 62–63.

The band is therefore calibrated the way the ratings are. With `V0` the base-case magnitudes at
`lambda = 1`, `d-_i = max_j (V0_i - |V_i^(j)|)^+` and `d+_i = max_j (|V_i^(j)| - V0_i)^+` over every
non-bridge single outage j, and `d-_25`, `d+_25` their 25th percentiles over PQ buses,

    lo_i = min(V_min, V0_i - alpha max(d-_i, d-_25)),   hi_i = max(V_max, V0_i + alpha max(d+_i, d+_25)).

The band contains `[V_min, V_max]`, and each N-1 state at the base dispatch lies inside it with
margin `(alpha - 1) d_i`. Every PQ bus is monitored; the v8 exclusion of buses already outside
the band is no longer needed. On IEEE 118 this lowers the floor at 22 of 64 PQ buses (lowest
0.886 p.u.) and leaves every ceiling at 1.05. `vband="fixed"` keeps the v8 convention.

**Definition D1 (security of a first contingency).** k is *AC-secure* if there exist `u in U_k`
and, for every scenario s, a solution of `Phi_s(x; u) = 0` that satisfies every criterion.
Otherwise k is *AC-insecure*.

The definition asks for existence of an acceptable solution. It does not say which solution the
system reaches. The enclosures of D.2 select the solution continued from the post-k operating
point: the enclosure box contains exactly one solution (the chord map is a contraction on it), and
the box is anchored at the post-k state. The insecurity proof of D.3 is stronger than needed: it
excludes every AC solution, on every branch of the solution set.

**Two facts carried over from Part B, and one that is not.**

1. Order matters: u is chosen after k, before j.
2. One u must serve every j: passing each `(k, j)` with its own u does not make k secure.
3. Helly's theorem (v8 Theorem 6) does *not* carry over. Let `F_s = {u : scenario s has an
   acceptable solution}`. In the linear model each `F_s` is convex, so an infeasible family has an
   infeasible subfamily of at most `d + 1` members. In AC the `F_s` need not be convex. In one
   dimension, `A = [0,1] U [2,3]`, `B = [0,1] U [4,5]`, `C = [2,3] U [4,5]` meet pairwise and
   have empty triple intersection, so the `d + 1 = 2` bound fails. Witness sizes in AC are
   therefore not bounded by Theorem 6. They are bounded in the convex relaxation (Theorem D4).

## D.2 Secure: an adjustment and its proof

**Lemma D1 (criteria over an enclosure box).** Let a rigorous enclosure (Theorem C5) give
`|V_i - Vhat_i| <= rho_i` at every bus (`rho = 0` at the slack). Then

* `| |V_i| - |Vhat_i| | <= rho_i`;
* for a branch end with current row `y` (`I = y V`, `y` the exact model stamps),
  `|S| <= |Shat| + rho_f (|y| |Vhat| + |y| rho) + |Vhat_f| (|y| rho) + gamma_{n+3} |Vhat_f| (|y| |Vhat|)`,
  where `n` is the number of nonzeros of `y` and the last term bounds the rounding of the
  computed `Shat = fl(Vhat_f conj(y Vhat))`.

*Proof.* `S - Shat = (V_f - Vhat_f) conj(y V) + Vhat_f conj(y (V - Vhat))`, and
`|y V| <= |y| |Vhat| + |y| rho`. The rounding term is Higham's bound for a sum of `n` products
followed by one multiplication. The bounds are evaluated with `up()` inflation. ∎

**Theorem D1 (proven security).** Suppose that for some `u* in U_k` (stored as doubles, which
are the model data, plan C.8) the post-k state and every post-(k, j) state are enclosed by
rigorous enclosures, and the Lemma D1 bounds satisfy every criterion. Then k is AC-secure with
adjustment `u*`, and the enclosed solutions are unique in their boxes.

*Proof.* Theorem C5 gives existence and uniqueness of each solution in its box; Lemma D1 bounds
each criterion over the box. ∎

**How `u*` is found (Algorithm D1, sequential linear programming with constraint generation).**
This step is a heuristic. Its output is checked by Theorem D1, so its correctness does not depend
on convergence arguments.

1. `u = 0`. Solve the post-k state and every post-(k, j) state by Newton from the post-k state.
2. Collect the rows `(s, chi)` with `h_chi(x_s(u)) > -tau_a` (near-active or violated).
3. Linearize each collected row in u at the current states:
   `dx_s/du = J_s^-1 E_P`, with `E_P` the columns of the generator buses' real-power equations,
   and `dh/du = grad h(x_s)^T dx_s/du`.
4. Solve the LP `min sum |u|` over `U_k` with every collected row
   `h + dh/du (u' - u) <= -tau`, plus the trust region `|u' - u| <= Delta`.
5. Re-solve the AC states at `u'`. Stop when no row exceeds `-tau`; prove secure by Theorem D1. If the
   LP is infeasible, or 20 iterations pass, hand k to D.3 with the collected scenarios.

The margin `tau` (relative 1e-3 on thermal rows, 1e-4 p.u. on voltage rows) leaves room for the
enclosure radius, which is below 1e-6 p.u. on the test systems.

**Witnesses of a secure k.** As in Part B, the scenarios whose rows carry nonzero multipliers at
the final LP. They fix the adjustment cost to first order; they are not needed for the proof,
which covers every scenario.

## D.3 Insecure: a relaxation and its proof

**The lifted model.** For scenario s, set `c_ii = |V_i|^2` and, for each connected bus pair
`(i, l)`, `w_il = c_il + j s_il = V_i conj(V_l)`. Every quantity of the problem is linear in
`(c, w)`:

* branch end flow `S^from = conj(y_ff) c_ff + conj(y_ft) w_ft`,
  `S^to = conj(y_tt) c_tt + conj(y_tf) conj(w_ft)` (stamps of plan C.8);
* bus balance `P_i + j Q_i = sum of end flows at i + conj(ysh_i) c_ii`;
* PV and slack magnitudes `c_ii = |V_i^set|^2`; voltage criteria `V_min^2 <= c_ii <= V_max^2`.

In the LP each branch-end flow is its own variable pair `(p_e, q_e)`, tied to `(c, w)` by
its defining equalities and boxed by `|p_e|, |q_e| <= R` (implied by `|S| <= R`). Then every
row has exact coefficients.

What is lost is `|w_il|^2 = c_ii c_ll` and the cycle condition on angles. Jabr's relaxation keeps
the convex half, `c_il^2 + s_il^2 <= c_ii c_ll`, a rotated second-order cone.

**Lemma D2 (polyhedral outer approximation).** For every unit vector `n in R^3`,
`n_1 2 c_il + n_2 2 s_il + n_3 (c_ii - c_ll) <= c_ii + c_ll` holds on the cone. For every angle
phi, `Re(e^{-j phi} S) <= R` holds whenever `|S| <= R`. Any finite set of these cuts, with the
linear constraints above, defines a polyhedron `P_s(u)` that contains the lifted image of every
acceptable AC solution of scenario s at control u.

*Proof.* The cone is `||(2 c_il, 2 s_il, c_ii - c_ll)|| <= c_ii + c_ll`; apply Cauchy–Schwarz. The
second is `Re(e^{-j phi} S) <= |S|`. The lifted image satisfies the linear constraints exactly
and the cone with equality. ∎

**Theorem D2 (relaxation proof of insecurity).** Let `W subset C \ {k}`. If there is no
`u in U_k` such that `P_k(u)` and every `P_(k,j)(u)`, `j in W`, are nonempty at the same time, then
k is AC-insecure.

*Proof.* If k were secure with adjustment u, the lifted images of its acceptable solutions would
lie in every `P_s(u)` by Lemma D2. ∎

The test is one LP over `u` and one copy of `(c, w, Q_pv)` per scenario in `{k} U W`. It is
infeasible only if the relaxation is; a feasible relaxation leaves k undecided (or secure, if
D.2 succeeds).

**Theorem D3 (a rigorous infeasibility bound from an approximate dual).** Write the relaxation
with every inequality and both sides of every equality softened by one scalar `t`:
`min t  s.t.  A z <= b + t 1,  l <= z <= ub`, with finite bounds on every variable. For any
`y >= 0`, put `r = A^T y` and `N(y) = sum_i min(r_i l_i, r_i ub_i) - b^T y`. If `N(y) > 0`, the
unsoftened relaxation (`t = 0`) is infeasible, and every feasible `(z, t)` has
`t >= N(y) / (1^T y)`.

*Proof.* At `t = 0`, `y^T (A z - b) <= 0` gives `r^T z <= b^T y`, while `r^T z >= sum_i
min(r_i l_i, r_i ub_i)` on the box, so `N(y) <= 0`. In general `t (1^T y) >= r^T z - b^T y >=
N(y)`. ∎

The softened form is used only to get a good `y` from the solver: its optimum always exists,
and its duals are the Farkas multipliers of the infeasible system. `N(y)` is evaluated in floating
point and reduced by `2 gamma_K ((|A|^T |y|)^T max(|l|, |ub|) + |b|^T |y|)`, `K` the number of
variables plus rows plus the largest column count. All entries of `A` and `b` are model data or
exact: stamp entries and their real and imaginary parts, signs, shunts, injections, ratings. The
cut coefficients are not exact functions of anything, which does not matter. A cut is valid for
any stored unit-or-shorter direction, so directions are shrunk by `1 - 4u`. The two coefficients
`n_3 - 1` and `-n_3 - 1` are rounded down, which weakens the row because `c >= 0`.

This is the safe-bound argument of Neumaier and Shcherbina (2004) applied to the phase-1 problem.
It needs any `y`, not an exact one: the LP solver's duals, rounded however they were rounded,
give a valid bound. The rounding of the bound itself is enclosed with `gamma` factors, as in plan
C.8. Finite bounds come from the problem: `c_ii` lies in the voltage band (PQ) or is fixed (PV,
slack); `|c_il|, |s_il| <= sqrt(c_ii^max c_ll^max)` by the cone; `u` lies in `U_k`. The reactive
output of PV buses and the slack's real power do not appear: their balance rows are dropped,
which is exact because those injections are free in the model.

**Theorem D4 (witnesses in the relaxation).** The set `G_s = {u : P_s(u) nonempty}` is a
polyhedron (a projection of one). If the `G_s`, `s in {k} U W`, have empty intersection with
`U_k`, some subfamily of at most `d + 1` of them does, `d = dim U_k`.

*Proof.* Helly's theorem for convex sets in `R^d`. ∎

So an insecurity proof always has a small witness: at most `d + 1` scenarios. Chinneck's deletion
filter, applied to scenarios, finds an irreducible one. Scenarios whose rows carry zero weight in
the multiplier `y` of a proof are dropped before the filter runs: no other row touches their
variables, so `y` restricted to the remaining rows is the same proof with the same `N(y)`.

### D.3a Tightening the relaxation

The relaxation of D.3 is Jabr's: a 2x2 condition on each bus pair. On meshed networks it admits
points with *fictitious losses*: a cone gap `c_i c_l - |w_il|^2 > 0` raises the real power
dissipated on a branch above `r |I|^2`, the slack and the adjustable units supply the difference,
and the redistributed flows remove overloads that no AC state can remove. On IEEE 118, first
contingency k = 2 with partner j = 9, the relaxation point dissipates 5.5 p.u. against 1.1 p.u. in
the AC state at the same dispatch, and the overload on branch 5 disappears. Three valid
strengthenings are implemented; each row holds at every lifted AC point that meets the criteria,
and each is rounded so that the stored row stays valid.

**Lemma D3 (current cuts).** For a branch with end stamps `y_aa, y_ab` (own and other end),
`|I_a|^2 = |y_aa|^2 c_a + |y_ab|^2 c_b + 2 Re(y_aa conj(y_ab) w_ab)`, which is linear in the lifted
variables. Every acceptable state has `|V_a| |I_a| = |S_a| <= R` and `|V_a|^2 >= lo_a`, so

    |y_aa|^2 c_a + |y_ab|^2 c_b + 2 Re(y_aa conj(y_ab) w_ab) <= R^2 / lo_a.

The right side is rounded up after adding `gamma_16 sum |coef| max|z|`, which covers the error in
the computed coefficients.

**Lemma D4 (clique PSD cuts).** Let `H` be a chordal extension of the network graph and `K` one
of its maximal cliques. For any two buses the product `V_a conj(V_b)` exists whether or not a
branch joins them, so every pair of `H` is lifted in every scenario. The clique matrix
`M_K = [V_a conj(V_b)]_{a,b in K}` is Hermitian positive semidefinite at every AC point, so for any
complex vector `v`, `v^H M_K v >= 0` is a valid linear inequality in `(c, w)`. Separation takes
the eigenvector of the most negative eigenvalue of `M_K` at the LP point. With all such cuts the
relaxation converges to the chordal SDP relaxation, which contains the cycle information that the
2x2 cones miss. On IEEE 118, `H` has 368 pairs (179 network pairs) and 92 cliques of size 3 to 8.

**Conic oracle.** Kelley cutting planes converge slowly on cones. When Clarabel is available, the
exact SOC / chordal-SDP problem `min t` is solved once per call, and its dual cone multipliers are
turned into cuts of the three validated formats: a second-order dual `(z_0, z_1)` gives the unit
direction `-z_1 / |z_1|` (a cone or thermal cut), and a PSD dual `Z >= 0` on the real embedding
`[[Re M, -Im M], [Im M, Re M]]` gives its eigenvectors `[x; y]`, each the clique cut with
`v = x + i y`. Only the choice of cuts comes from the conic solver. The proof is still Theorem D3
on the LP.

**Limit of convex relaxations (measured).** On k = 2 the exact chordal SDP relaxation with the
current cuts has optimal `t` of order 1e-9 for the pair `(2, 9)`, with the slack held to its unit
limits or not, while the SLP's smallest maximum violation over the same scenarios is +0.351 from
every start. No inequality valid for this SDP relaxation can therefore prove k = 2 insecure.
Proofs for such cases need a nonconvex step: branching on the state (voltage magnitudes and pair
angles with QC envelopes) or bound tightening.

**How much branching (measured, Nov. 2).** To see whether state branching could close k = 2, the
relaxation of `{2, (2, 9)}` was re-solved with *assumed* bounds on the state, the redispatch left
free. These are probes, not proofs: a bound that is not itself proved proves nothing. The voltage
bands were centered on the AC states at the SLP's best control; the angle limits act on every
network pair through `|Im(w e^{-j phi0})| <= tan(Delta) Re(w e^{-j phi0})` and a QC-style lower
plane `Re(w e^{-j phi0}) >= cos(Delta) L(c_a, c_b)` under `sqrt(c_a c_b)`.

| Assumed state bounds | Relaxation |
|---|---|
| every branch angle within 45°, 20° or 10° of zero | feasible |
| every PQ \|V\| within ±0.05, ±0.02 or ±0.01 p.u. of the AC states | feasible |
| \|V\| ±0.01 p.u. and every branch angle within ±5° of its AC value | feasible |
| \|V\| ±0.01 p.u. and every branch angle within ±2° of its AC value | infeasible, bound 1.7e-4 |
| \|V\| ±0.01 p.u. and every branch angle within ±1° of its AC value | infeasible, bound 6.4e-4 |

The AC states themselves have branch angles up to 11° (30 branches above 5°), so a uniform 10° or
5° limit cuts off the true state; those rows are reported for completeness and say nothing. The
relaxation becomes infeasible only when all 179 angles are pinned to about ±2° *and* all 64 PQ
magnitudes to ±0.01 p.u., and even then its bound (1.7e-4) is three orders below the AC
violation (0.35). A spatial branch-and-bound would have to cover the reachable states with boxes
of that size in about 240 dimensions. For k = 2 that is not a practical proof, and the
contingency is reported with the evidence of D.4a instead.

## D.4 Algorithm D2 (deciding one first contingency)

1. Run Algorithm D1 (trust-region SLP, below). If it ends with all rows at or below 0, prove security by
   Theorem D1. Success: **secure** (`pass0` if `u = 0`, `pass_rd` otherwise).
2. Otherwise add to `W` the *conflict set*: the scenarios within 2e-3 of the worst value where the
   SLP stopped, at most 10 per round. Build the relaxation of `{k} U W` (cuts of D.3 and D.3a,
   the conic oracle if available, then LP separation until no cut is violated by more than 1e-7 or
   `t` has stayed at 0 for 3 rounds), and evaluate Theorem D3. Positive bound: **insecure**; reduce
   `W` to the witness.
3. Otherwise take the relaxation's `u_R`, solve the AC states there, add up to 10 violated
   scenarios to `W` (largest violation first), and restart Algorithm D1 from `u_R`. After six
   rounds, or after the wall-time budget (900 s per first contingency; each LP is capped at
   600 s), go to step 4.
4. (Added Nov. 3, D.4c.) Run the multistart minimax search from the evidence control, `u = 0`,
   the centre of `U_k` and `MS_RANDOM` Latin-hypercube points (budget `MS_BUDGET`, 1,800 s). A
   control with every criterion below `-2e-5` is proved secure by Theorem D1: **secure**
   (`found_by = "minimax"`). Otherwise **undecided**, with the phase reached, the SLP history and
   the evidence of D.4a (whose `upper` the search can only lower).

**Conic oracle fallback (Nov. 3).** Clarabel returned `NumericalError` on 7 IEEE 118 first
contingencies. A failed solve is now retried once with static regularization 1e-4 and
tolerances loosened to 1e-5 (a middle setting, 1e-5 / 1e-6, cost 1–4 min per call on ACTIVSg200
and was dropped). If both attempts fail, the last finite dual still chooses
cuts. This is safe because the oracle only picks directions: every unit direction gives a valid cut
(Lemmas D2, D4), so an unconverged dual can weaken the relaxation but never invalidate it. On
k = 10 the 1e-4 setting solved (conic `t = +7.4e-4`, 4,548 cuts). Rerun with the fallback, the
five of the seven that were still undecided (10, 15, 16, 167, 169) all became proofs (D.5).

**Capping the clique cuts from the dual (Nov. 3).** On ACTIVSg200 (cliques up to 13 buses) an
unconverged clique dual turned almost every eigenvector into a cut: k = 91 got 22,446 cuts, and
its first LP (164,328 rows) hit the 600 s limit, so no bound was obtained (`lower = -inf`). Two
settings now limit this: `PSD_DUAL_REL`, the eigenvalue threshold relative to the largest
(default 1e-9, the old rule), and `PSD_DUAL_MAX`, the number of eigenvectors kept per clique and
scenario (default 0, no cap). With 1e-3 and 1 (`psd_rel=1e-3 psd_max=1`), k = 91 got 9,159 cuts,
its LP solved in 177 s with safe bound +1.6e-2, and it was proved insecure with witness (91, 51);
with at most 3 per clique the same LP took more than 8 min. Like every choice of direction, the
cap changes strength only, never validity. The IEEE 118 runs used the defaults.

**Algorithm D1 as implemented.** Each SLP step solves the elastic LP
`min M s + sum |u'|` subject to `h + g (u' - u) <= -tau + s`, `s >= 0`, over the collected rows,
inside the box `|u' - u| <= rho (hi - lo)`. The elastic variable makes the LP always feasible, so
a step still lowers the worst violation when no step removes all of them. A step is accepted when
the worst AC criterion over all scenarios decreases; `rho` then doubles (up to 1), otherwise it
shrinks by 4, starting from 0.05. The first version, with `rho = 1` at the start and no elastic
variable, jumped across the whole control box on the first step (163 MW on k = 40), created new
overloads, and stopped when the LP became infeasible.

### D.4a Undecided outcomes and their evidence

An undecided first contingency keeps the best control the SLP found over all rounds
(`record["evidence"]`):

* `upper`: the largest criterion value over all scenarios at that control. No control the method
  found does better. A positive `upper` means every adjustment it tried leaves some scenario in
  violation.
* `lower`: the best Theorem D3 bound reached. The minimax value
  `phi_k* = min_u max_s max_chi h_chi` lies in `[lower, upper]` whenever the relaxation covers
  every scenario, and in `[-inf, upper]` otherwise. A proof of insecurity needs `lower > 0`.
* `u`, `scen` and `row`: the control and the binding scenario and criterion, so that the violation
  can be reproduced by an independent solver (`d2_verify.py` re-solves it with pandapower).

`upper` is the value at one computed control (for the AC solutions Newton found there), so it
bounds `phi_k*` from above. A positive `upper` does not show `phi_k* > 0`; it is not a proof that
k is insecure. Such a contingency is reported as **undecided, likely
insecure** with the interval `[lower, upper]`, and it belongs in a bounding set as an unresolved
item: the set is exact for every other first contingency.

### D.4b Witnesses of a secure first contingency

In Part B the witness of a secure k is the set of rows with nonzero multipliers at the optimum.
Solving the program with those rows alone returns the same optimal adjustment. AC has no
optimality statement of that kind, and the scenarios that the SLP of D.2 collects (median 10.5,
up to 174) are a record of its path, not a minimal set. The witness is therefore defined by
sufficiency.

**Definition D2 (sufficient partner set).** `W' subset C \ {k}` is *sufficient* for k if Algorithm
D1, run from `u = 0` on `{k} U {(k, j) : j in W'}` alone, ends feasible at a control `u(W')` at
which *every* scenario of k has an AC solution within limits.

A deletion filter over the collected partners finds an irreducible sufficient set: try to drop
each partner in turn and keep the drop if the rest is still sufficient. Partners are tried in
increasing order of their worst criterion at the recorded control, so the least binding go first.
The final control is proved secure by Theorem D1 over every scenario, so the statement
"k is secure, and the adjustment computed against `W_k` alone secures it" carries a proof.
Irreducibility is relative to Algorithm D1 (a heuristic): it means no single partner can be dropped
from `W_k` without the computed adjustment failing some scenario. It does not mean that no
smaller set exists. The AC bounding set with redispatch is then `U_k {k} x W_k`, with `W_k` the
irreducible insecurity witness (D.3) or the irreducible sufficient set (here), and the undecided
first contingencies listed separately.

Code: `ACAdjust.secure_witness`. Script: `d4_secure_witness.py`.

### D.4c Minimax search for undecided cases

At the recorded evidence control, the linearized minimax LP over the *whole* ramp box,
`min t s.t. h + g (u' - u) <= t` over every row within 0.02 of the worst, is still positive for
k = 33, 40, 95 and 98. These controls are therefore first-order stationary points of
`phi(u) = max_s max_chi h`. For k = 144 the same LP reached -4.9e-5, so Algorithm D1 had stalled
short of a local minimax point. Its fixed target margin (1e-4 p.u. on voltage rows) cannot be met
there, and the `sum |u|` term competes with the violation.

The search has three parts, none of which affects soundness:

* **Minimax SLP** (`ACAdjust.minimax`, Madsen type). It solves `min t` subject to
  `h + g delta <= t` over every row of every scenario that could reach the current worst value
  within the step (`h + |g| rho span > phi - 1e-3`), inside `|delta| <= rho span`. A step is
  accepted when the actual decrease is at least 1% of the predicted one. `rho` doubles above
  ratio 0.75 and halves below 0.25. There is no margin and no cost term.
* **SQP polish** (`ACAdjust.polish`). SLSQP on `min t, h_r(x_s(u)) <= t`, with each state an
  implicit function of u (Newton per scenario, exact gradients `J_s^-1 E_P`), over the rows that
  can reach the worst value inside a trust box. Each step is re-checked over all scenarios.
* **Multistart** (`ACAdjust.multistart`): the evidence control, `u = 0`, the centre of `U_k` and
  Latin-hypercube points.

A first trial of SLSQP alone with a wide trust box (0.25 of each range) failed: rows outside its
active set rose sharply (worst +0.34 from +8e-5), so the trust box must stay small and every step
must be checked against all scenarios.

**Soundness.** Every secure outcome carries Theorem D1, and every insecure outcome carries
Theorems D2–D3. Neither depends on the SLP converging, on the LP solver's accuracy, or on the
Newton tolerances.

**What it does not cover (yet).** Reactive limits of generators (PV buses keep their voltage with
unlimited reactive output, as in all of Part C); controls other than real power (voltage
setpoints, taps, phase shifters, switched shunts, load interruption); outages of shunts and DC
poles in AC; islanding pairs; stability. Each enters the same framework: a control adds columns
to the SLP and the relaxation, an element outage adds a scenario, and a reactive limit adds a
complementarity condition, which the relaxation can keep only in convex form (the limit itself,
`Q_min <= Q <= Q_max`, with the voltage free in its band).

## D.5 Results: IEEE 118, lambda = 1.0, ramp 10%

Scripts: `d1_ac_adjust.py` (decide), `d2_verify.py` (independent checks), `d3_state_probe.py`
(the probe of D.3a). Data: `paper3_ac_screening/results/d1_case118_1.0.json` (full sweep, Oct. 31 to Nov. 1,
8.3 h, relaxation of D.3 without the D.3a cuts), `d1_case118_1.0_tight.json` (the 28 undecided
first contingencies of that sweep, rerun with D.3a and the evidence record, Nov. 2, 8.0 h),
`d1_case118_1.0_fallback.json` (the 5 of those whose conic oracle had failed, rerun with the
Clarabel fallback, Nov. 3, 10 min each), and the matching `d2_*.json` and `.log` files.

**Outcome of all 177 first contingencies** (each rerun replaces the records it covers):

| Outcome | Count | Proof | Notes |
|---|---|---|---|
| secure without adjustment (`pass0`) | 29 | Theorem D1 | |
| secure with adjustment (`pass_rd`) | 62 | Theorem D1 | redispatch median 61 MW, max 312 MW |
| insecure (`fail`) | 67 | Theorems D2–D3 | every witness is one scenario `(k, j)`, minimal |
| undecided, likely insecure | 19 | none | evidence interval `[lower, upper]` of D.4a |

* **Secure outcomes checked independently.** pandapower re-solved the post-k state and every
  post-(k, j) state of the 91 secure first contingencies at the proven-secure adjustment: 16,016 AC
  solves, all converged, worst criterion −9.28e-6 (inside every limit), equal to the guaranteed
  bound within 6e-10. The largest enclosure radius was 9.1e-6 p.u.
* **The four new proofs** (k = 36, 128, 129, 155) came from the D.3a cuts. Each took under 60 s and
  has a one-scenario witness: (36, 30), (128, 129), (129, 128), (155, 154), with bounds 5.7e-4 to
  6.7e-3.
* **Five more from the Clarabel fallback.** k = 10, 15, 16, 167 and 169 were undecided only because
  the conic oracle had returned `NumericalError` and the LP went on with Kelley cuts alone. With the
  fallback (regularization 1e-4, tolerance 1e-5) the oracle converged in every round, and all five
  were proved insecure in 7 to 10 min, each with a one-scenario witness: (10, 173), (15, 173),
  (16, 173), (167, 30), (169, 30), bounds 6.9e-6 to 1.3e-3. All seven `NumericalError` cases of the
  first sweep are now proofs, so in each of the 19 undecided first contingencies the oracle converged.
* **Undecided evidence checked independently.** For each of the 24 (now 19), pandapower re-solved the binding
  scenario at the recorded control and reproduced `upper` within 7.8e-10. In every one the
  relaxation stayed feasible (`lower` between −2.1e-10 and −1.4e-11, i.e. zero up to the safe-bound
  rounding), so these are the cases of the D.3a limit: the convex relaxation cannot separate them.
* **Sizes of the evidence.** Sorted `upper`: 0.0001 (k = 144), 0.0013 (33), 0.0043 (40),
  0.0058 (95), 0.0105 (98), then 0.033 to 0.43. Fourteen of the 19 have a best violation of 3% or
  more; k = 2, 9 and 176 are above 35%. The five below 2% are where a better local search might
  still find a secure adjustment.
* **Budget.** The 900 s budget is checked between phases, and one LP may run 600 s, so a decision
  took up to 1,473 s. The Clarabel oracle returned `NumericalError` on 7 first contingencies
  (10, 15, 16, 128, 129, 167, 169); the LP cutting planes continued without it.

**Secure witnesses (D.4b, Nov. 3).** `d4_secure_witness.py`, data `d4_case118_1.0.json`. The
875 partners that the SLP collected for the 62 `pass_rd` first contingencies reduce to 113
irreducible sufficient partners: 1 for 28 first contingencies, 2 for 20, 3 for 11 and 4 for 3
(k = 168: 174 to 3). Every final control is proved secure by Theorem D1 (worst margin −9.3e-6,
largest radius 7.7e-6 p.u.). For k = 105 the collected set was not sufficient from `u = 0`: the
SLP on 9 scenarios took another path, and its control overloaded scenario (105, 181). That partner
was added, and the filter then gave 2. The witness-only controls redispatch less (median 46 MW
against 61; 10 of 62 differ by more than 1 MW) because the SLP sees fewer near-active rows.
1.8 h in all, mean 15 SLP runs per first contingency.

**The AC bounding set with redispatch on IEEE 118** is 67 insecurity pairs + 113 sufficient
pairs = 180 ordered pairs (of about 31,000), plus the undecided first contingencies.

**Minimax search on the five near-zero undecided cases (D.4c, Nov. 3).** `d5_minimax.py`, data
`d5_case118_1.0.json`. 19 starts each (evidence, zero, centre, 16 Latin-hypercube points). None
became secure.

| k | `upper` before | best local minimax | spread over 19 starts |
|---|---|---|---|
| 144 | 8.1e-5 | 4.0e-5 | 4.2e-6 |
| 33 | 1.33e-3 | 1.23e-3 | 1.2e-5 |
| 40 | 4.30e-3 | 4.25e-3 | 4.3e-6 |
| 95 | 5.83e-3 | 5.82e-3 | 6.0e-6 |
| 98 | 1.052e-2 | 1.050e-2 | 1.3e-5 |

Every start reaches the same minimax value to within 1.3e-5 (runs of 30 min to 3.8 h per k). That is evidence, not proof, that
these are global minima and that the five are insecure. They stay undecided, now with a
reproducible minimax value.

**AC against DC.** Part B's DC adjustment with the same ratings, on the same first contingencies
(rows AC, columns DC):

| AC \ DC | fail | pass0 | pass_rd |
|---|---|---|---|
| fail | 39 | 9 | 19 |
| pass0 | 0 | 26 | 3 |
| pass_rd | 0 | 13 | 49 |
| undecided | 11 | 1 | 7 |

The DC model calls 28 of the 67 proved-insecure first contingencies secure (9 without any
adjustment). It never calls a proved-secure one insecure. The linear model is therefore not a
safe screen for AC N-1-1 with adjustment on this system, in the direction that matters.

## D.6 Results: ACTIVSg200, lambda = 1.0, ramp 10%

Data: `paper3_ac_screening/results/d1_case_illinois200_1.0.json` (one record per first contingency, merged
from the runs below), `d2_case_illinois200_1.0.json`, `d4_case_illinois200_1.0.json`, with
`.log` files. The system: 173 first contingencies, 37 controls (Helly bound 38), 162 monitored
buses, a chordal extension with 732 pairs and 108 cliques of up to 13 buses. The N-1 calibration
of D.1a lowers the floor at 34 buses (lowest 0.907).

**How it was run (Nov. 3).**

1. A sweep of all 173 in 8 processes (budget 900 s, LP limit 600 s, minimax budget 900 s with
   4 random starts, conic fallback on), 3.4 to 4.3 h per process.
2. Of the 61 undecided, most had no relaxation bound at all (`lower = -inf`). Clarabel logged 83
   failed attempts, the unconverged clique duals produced 10,000 to 22,000 cuts, and the first
   LP hit its time limit. The 46 without a bound were rerun with the capped clique cuts
   (`psd_rel=1e-3 psd_max=1`, D.4). Two of them (17, 38) were stopped by the session's memory
   guard and keep their sweep records.
3. A bug showed up there. If the budget ran out in the first relaxation call of the witness
   filter, that call was outside the `try`, so the timeout reached `first()` and the record was
   saved as undecided *with a proof already found* (safe bound > 0 in `relax`). This hit 18
   records and none on IEEE 118, where every proof came well inside the budget. Fixed (a proof is
   never discarded for lack of time; the proved set is kept with `witness_minimal = False`), with
   a regression test. The 18 were rerun with budget 2,400 s and all became `fail`.
4. `d2_verify.py` started every pandapower solve from the previous scenario's result. On
   ACTIVSg200 one diverged scenario poisoned all later solves (1 of about 170 converged). It now
   starts each solve from the base-case solution; IEEE 118 rechecked unchanged (worst −9.28e-6).

**Reruns (Nov. 5), at most 6 processes.**

5. The 13 undecided without a relaxation bound (the 10 that timed out with the cap, and 2, 17,
   38) were rerun with budget 7,200 s, LP limit 1,800 s and the cut cap. The earlier runs had
   stopped at the 900 s budget right after their first LP. Three became `fail` (2, 83, 111). The
   other ten now have a bound (zero up to rounding). In 59, 129 and 164 every LP round that
   finished was feasible, but the last hit the LP limit, so the record keeps `lower = -inf` with
   the best completed round in `lower_partial`. No memory errors at 6 processes.
6. The 14 insecure whose witness filter had run out of time were rerun with budget 7,200 s. All
   14 finished, in 5 to 75 min each. 2 and 83, proved in step 5 without a confirmed-minimal
   witness, were rerun with 14,400 s; k = 83 took 3.9 h. All 16 witnesses are now confirmed
   irreducible. 10 of them shrank, all but k = 107 to a single scenario.
7. The 19-start minimax search of D.4c (`d5_minimax.py`, `d5_case_illinois200_1.0.json`) on the
   seven undecided below 2% (186, 129, 83, 164, 111, 113, 80). None became secure. For each, the 19
   local values agree within 3.4e-10 and equal the earlier `upper`. Two of the seven (83, 111)
   were proved insecure in step 5, which is consistent with what the agreement suggested.
8. `d2_verify.py` rerun on the merged records.

**Outcome of all 173 first contingencies:**

| Outcome | Count | Proof | Notes |
|---|---|---|---|
| secure without adjustment (`pass0`) | 21 | Theorem D1 | |
| secure with adjustment (`pass_rd`) | 11 | Theorem D1 | redispatch median 46 MW, max 115 MW |
| insecure (`fail`) | 109 | Theorems D2–D3 | witnesses: 107 of one scenario, one of two (k = 107), one of five (k = 83) |
| undecided, likely insecure | 32 | none | evidence `[lower, upper]` |

* **Secure outcomes checked independently.** pandapower re-solved the 5,482 post-k and
  post-(k, j) states of the 32 secure first contingencies at the proven-secure adjustment: all
  converged, worst criterion −8.0e-5, never above the guaranteed bound and at most 1.1e-5 below it.
  The largest enclosure radius was 2.3e-6 p.u.
* **Insecure.** Safe bounds 3.4e-6 to 0.16. All 109 witnesses are irreducible: 114 pairs.
* **Secure witnesses (D.4b).** The 25 partners the SLP collected for the 11 `pass_rd` first
  contingencies reduce to 14 (one partner for 8, two for 3), all proved secure (worst margin
  −8.0e-5). For k = 115 the witness-only control needs 24.7 MW against 83.8 MW.
* **The AC bounding set with redispatch on ACTIVSg200** is 114 + 14 = 128 ordered pairs
  (of about 29,800), plus the 32 undecided first contingencies.
* **Undecided.** pandapower reproduced all 32 recorded violations within 5.7e-10. For 29 the
  relaxation was solved and is feasible (`lower` zero up to rounding), the limit of D.3a again.
  For 59, 129 and 164 every completed LP round was feasible (best safe bounds −2.0e-11, −4.9e-11,
  −3.5e-5) but the last round hit the LP limit. Sorted `upper`: 5.3e-4 (k = 186), 1.65e-3 (129),
  9.3e-3 (164), 1.70e-2 (113), 1.76e-2 (80), then 0.022 to 0.64. 24 of the 32 are 3% or more over
  a limit at the best control found. The five below 2% had the 19-start search (step 7).

**AC against DC** (rows AC, columns DC):

| AC \ DC | fail | pass0 | pass_rd |
|---|---|---|---|
| fail | 98 | 6 | 5 |
| pass0 | 0 | 19 | 2 |
| pass_rd | 0 | 3 | 8 |
| undecided | 23 | 3 | 6 |

As on IEEE 118, DC never calls a proved-secure first contingency insecure, and it calls proved-
insecure ones secure: 11 of 109 here (6 without adjustment), against 28 of 67 on IEEE 118. DC
calls 23 of the 32 undecided insecure.

**Comparison of the two systems.** The undecided share is 11% on IEEE 118 (19 of 177) and 18% on
ACTIVSg200 (32 of 173). After the reruns, every undecided case on both systems is one where the
relaxation is feasible (for three on ACTIVSg200, in every round that finished), so the gap is the
D.3a limit and not lack of time. Time still costs more on ACTIVSg200: the conic and LP solves are
larger (cliques of up to 13 buses instead of 8), three proofs needed a 2 h budget, and confirming
the witness of k = 83 took 3.9 h. AC-versus-DC disagreement is a property of both systems, in the
same direction, but much smaller on ACTIVSg200 (10% of proved-insecure against 42%).
