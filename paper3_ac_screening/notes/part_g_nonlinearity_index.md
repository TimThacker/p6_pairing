# Part G: the outage contraction factor, generality, and reactive limits

*Name.* The quantity this part settles on (G.5) is the **outage contraction factor** `s_o`: the contraction factor of the post-outage fixed-point test (Theorem C3) for outage `o`, computed from the linear prediction without an AC solve. Earlier drafts called it the nonlinearity index; it measures how strongly the nonlinear remainder feeds back relative to the linear response, so it is a contraction factor, not an amount of nonlinearity. The other candidates of G.2 are called indices below.

Started 2026-11-25. Goal: one family of numbers per network and operating point that (i) measures how far the AC solution moves from a linear model after an outage, (ii) is a proven bound, or has a proven version, and (iii) predicts how much guaranteed screening saves (C4 coverage, Part F evaluations, DC screening misses). Prior work is surveyed in `notes/literature/nonlinearity_index.md`. G.1 summarizes the three closest papers from their full text.

## G.1 Closest prior work (full text read)

**Bolognani & Zampieri (TPWRS 2016; arXiv 1403.5031).**
- *Model:* PQ buses and a slack, any connected topology, lossy, `Z = Y_LL^{-1}`.
- *Existence (Banach):* `V0^2 > 4 ||Z||* ||s_L||`, where `||A||* = max_h ||A_h.||_2` is the largest row 2-norm.
- *Linear-approximation error:* `|v_h − v̂_h| <= (4/V0^3) ||Z_h.|| ||Z||* ||s_L||^2`. It also has a Hölder version, and a radial version in terms of path impedances.
- *Index:* the scalar `r = ||Z||* ||s_L|| / V0^2` is a proven, closed-form network index (existence if `r < 1/4`), though the paper does not present it as one. It can be recomputed per topology from `Z_o`.
- *Limits:* conservative ("quite conservative" on the one test feeder); PV buses are linearized without a bound; tested on a modified IEEE 123 feeder only; no outages, nothing meshed or transmission-scale.

**Dvijotham & Molzahn (CDC 2016).**
- *What it bounds:* `max |p^AC_i(V, θ) − p^DC_i(θ)|` over an operating box (voltage and angle-difference limits, injection ranges), with the SDP and QC relaxations plus bound tightening. Two convex programs per bus.
- *Which map:* the bound is on the *forward* map (same angles, compare injections). The authors note that the inverse map (same injections, compare states), which is what planning needs, is complicated by multiple AC solutions. They leave it open.
- *Cost and results:* IEEE 14 to 118 with ±0–50% injection variation. 118 takes 75 min, 98% of it bound tightening. The upper–lower gap is under 10 MW below 10% variation and grows quickly beyond.
- *Scope:* no topology changes.
- *Motivation they quote:* Stott, Jardim and Alsaç found no statistical pattern in DC error that would support "concise, meaningful indices". That is both the motivation for Part G and a warning about it.

**Goodwin, Maack & Sigler, "Power Flow Geometry and Approximation" (TPWRS 2025).**
- *Framework:* the power flow manifold `M(G, B)` is the graph of `Φ(v, θ)` in R^4n, with the Euclidean metric. The paper gives formulas for the second fundamental form `II` and the curvature tensor. The DC model is the tangent space of `M(0, B)` at the flat start.
- *Error estimate:* `|F_i(x* + v)| <= ½ ||II(v, v)|| ||grad F_i|| + O(||v||^3)`. This is local and not a proven bound; the remainder is only asymptotic.
- *Scalar curvature:* used as a qualitative indicator. The authors note that large values mean poor linear approximation, but small values do not mean a good one (a cylinder is flat).
- *Units:* the metric mixes units, and the curvature is "unitless" only up to an arbitrary scaling.
- *Outages are explicitly left open.* Perturbing `(G, B)`, "changing the parameters for a given branch", is named as "a novel approach for analyzing transmission security constraints" and left for future research.
- *Tests:* 3-bus, 30-bus and 57-bus examples.

**What this means for Part G.**
1. Nobody has an outage-indexed, proven version of any of these. The geometry paper names outages as open work.
2. Our enclosures already handle the inverse map with existence and uniqueness in a box, which Dvijotham–Molzahn leave open. That is the planning-relevant direction.
3. *Invariance.* Bolognani–Zampieri's `r` depends on the per-unit base through `V0` and `s`, and the curvature depends on the metric scaling. C3's contraction factor is a spectral radius `ϱ(|E J_o^{-1}| N(t))` of a nonnegative matrix, and that is unchanged under diagonal similarity, i.e. per-coordinate rescaling. *To prove: the Lipschitz matrix transforms as `D M D^{-1}` under `y -> D y`.* It is not invariant under nonlinear reparameterization, and that limit should be stated.

## G.2 Index candidates (per outage `o`, then aggregated per network and operating point)

| ID | Quantity | Proven bound? | Cost per outage | Notes |
|---|---|---|---|---|
| G-e | Empirical gap `e_o = ||y^AC_o − y^L_o||_inf / ||y^L_o − y_0||_inf`, for two linear models: polar linear (at the AC base) and DC | No (reference) | One AC solve | Separates DC *model* error (DC vs polar) from *nonlinearity* (polar vs AC) |
| G-s | Outage contraction factor `s_o` (C3) (`Polar.enclose(K)[4]`) | Yes | One single inverse | Already shown to predict C4 self-screening on 4 networks (extensions plan 4.5) |
| G-ρ | Guaranteed relative remainder `max_m rho_o,m / |Δy^L_o,m|` (C3) | Yes | Same | Componentwise ratio, invariant to diagonal rescaling |
| G-bz | Bolognani–Zampieri `r_o = ||Z_o||* ||s_L|| / V0^2`, generalized (PV buses as in their Sec. V, or via our edge form) | Yes (PQ part) | One inverse | Cheap closed-form baseline |
| G-dcb | DC angle stress `max_e |B^T L_o^† p|_e / K_e` (Dörfler–Chertkov–Bullo) | Yes (lossless) | One LODF update | Cheapest baseline |
| G-ii | Second fundamental form along the outage direction | No | Hessian products | Needs the `(G, B)` family; NREL's open item. Optional |

**Pairs.** The F1 per-pair gain `g_p` and the C4 discriminant `4 β q0` are the pair-level analogues of G-s. A network-level index from singles only is the main goal, since pairs are what we want to avoid enumerating.

**Aggregation.** Quantiles (50/90/max) over the non-islanding single outages, plus the "low share" (fraction with `s_o < 0.1`). Each is reported per network × operating point.

## G.3 Test plan: does an index predict what matters?

**Grid.** IEEE 118, ACTIVSg200, PEGASE 1354 and 2869, ACTIVSg2000 (sampled), each at:
- load levels λ ∈ {0.8, 0.9, 1.0, 1.1 (where solvable)};
- two redispatches (merit order, and a stressed transfer);
- a reactive-stressed case (generator voltage setpoints lowered).

**Targets, per cell.**
- *C4 coverage* (all pairs on the small systems; sampled on the large).
- *Part F evaluation fraction* on the small systems, with a per-criterion sampled brute force on the large ones (exact for the sampled criteria).
- *DC screening misses and false alarms* against AC.
- *C3 per-pair enclosure share.*

**Test.**
- Rank correlation across cells between each index and each target.
- Leave-one-network-out prediction of C4 coverage from the index.
- A candidate is useful only if it beats G-dcb, the cheapest baseline.

**Success.** One index whose network-level quantile predicts coverage within a factor of about 1.5 across networks it was not fitted on. Report honestly if none does; that would be Stott et al.'s finding, now with proven quantities.

## G.4 Order of work

1. *G-e and G-s on the four bundled networks at λ = 1.0.* N-1 AC solves only: minutes.
2. *The baselines G-bz and G-dcb.*
3. *The operating-point grid.* The targets C4 coverage and DC misses are cheap. Part F needs AC references on the large systems, so it is sampled.
4. *The invariance proof for G-s and G-ρ* (G.1, point 3).

## G.5 Step 1 results (2026-11-25; λ = 1.0)

Scripts: `g1_index.py` (indices), `g1_relate.py` (relations), `g1_light_sample.py` (C4 self-screening on PEGASE samples). Data: `paper3_ac_screening/results/g1_*.json`. Singles studied: all non-islanding outages on IEEE 118 (177) and ACTIVSg200 (173); 300 random ones on PEGASE 1354 and 2869. AC Newton converged on every one.

**Network summaries** (medians over singles unless noted):

| | IEEE 118 | ACTIVSg200 | PEGASE 1354 | PEGASE 2869 |
|---|---|---|---|---|
| `s_o` median | 0.074 | 0.236 | 0.069 | 0.064 |
| share `s_o < 0.1` | 60% | 32% | 61% | 64% |
| `e_ang_L` (nonlinearity, angles) median / p90 | 1.2% / 4.3% | 1.1% / 4.8% | 0.5% / 2.1% | 0.4% / 1.8% |
| `e_v_L` (nonlinearity, voltages) | 5.9% | 7.2% | 6.8% | 5.5% |
| `e_ang_DC` (DC error, angles) | 12.3% | 4.3% | 8.9% | 9.0% |
| `e_flow_DC` (DC error, MW flows) | 7.7% | 2.8% | 3.5% | 4.5% |
| `dv_ac` (voltage change DC ignores) | 0.0046 | 0.0080 | 0.0030 | 0.0025 p.u. |
| C3 single outages enclosed | 96% | 80% | 95% | 96% |
| Self-screening (C4) elements (from `systems_*.json`) | 62% | 8% | 23% | 30% |

**Rank correlation per element** (Spearman, over singles):

| | 118 | 200 | 1354 | 2869 |
|---|---|---|---|---|
| `s_o` vs realized angle nonlinearity `e_ang_L` | 0.85 | 0.87 | 0.83 | 0.84 |
| `s_o` vs realized voltage nonlinearity `e_v_L` | 0.54 | 0.80 | 0.62 | 0.64 |
| DC error `e_ang_DC` vs `e_ang_L` | −0.15 | −0.13 | −0.13 | −0.03 |

**C4 self-screening per element** (AUC of each index as a predictor of "not self-screening"; IEEE 118 and ACTIVSg200, all singles): `s_o` 0.97 / 0.95, `dv_ac` 0.87 / 0.91, `e_ang_L` 0.85 / 0.90, `rho_rel` 0.79 / 0.86; DC indices 0.41–0.50, i.e. no better than chance. This target is partly circular, since self-screening and `s_o` are built from related quantities. The correlations with realized nonlinearity above are not circular: `s_o` needs no AC solve.

**Findings.**
1. **The DC–AC gap is not a nonlinearity measure.** On all four networks, DC error is uncorrelated or slightly *negatively* correlated with the realized nonlinear error, element by element. DC error is dominated by model error (lossless, flat voltage, no reactive): median 4–12% of the outage's angle change, against 0.4–1.2% from nonlinearity. ACTIVSg200 has the *smallest* DC error and the *hardest* nonlinearity (most singles without a C3 enclosure, fewest self-screening elements). Quantifying the DC–AC difference therefore answers a different question (is DC adequate?), not the one that decides guaranteed screening.
2. **Within a network, the outage contraction factor ranks outages by realized nonlinearity** (Spearman 0.83–0.87 on angles, on all four networks, without an AC solve). It also predicts C4 self-screening (AUC 0.95–0.97).
3. **Across networks, the middle of the `s_o` scale is system-dependent; the ends are not.** Share of elements that are self-screening (C4) (cap 0.3 / 0.1, grid to α = 0.95), by `s_o` bin:

   | `s_o` | IEEE 118 (all 177) | ACTIVSg200 (all 173) | PEGASE 1354 (100 sampled) | PEGASE 2869 (40 sampled) |
   |---|---|---|---|---|
   | < 0.02 | 33/33 | 9/11 | 19/19 | 10/10 |
   | 0.02–0.05 | 39/39 | 11/17 | 18/28 | 5/9 |
   | 0.05–0.1 | 34/35 | 5/27 | 5/18 | 3/7 |
   | 0.1–0.25 | 32/44 | 1/37 | 1/19 | 0/7 |
   | ≥ 0.25 | 0/26 | 0/81 | 0/16 | 0/7 |
   | self-screening overall | 78% | 15% | 43% | 45% |

   - **The ends hold on every network.** Below 0.02 an element is self-screening, apart from 2 of 11 on ACTIVSg200. At 0.25 or more it never is.
   - **IEEE 118 is the outlier, not ACTIVSg200.** On 118 almost every element up to 0.25 is self-screening; on the other three the share falls off from 0.02.
   - **So results tuned on IEEE 118 overstate what transfers.** The network-level median of `s_o` is about the same on 118 and PEGASE (0.064–0.074), yet the self-screening share differs by a factor of almost 2.
   - **What sets the middle band** is the conservatism of C4 itself: the fixed cap box and the PSD shift (extensions plan 4.5). That is a property of the screening test, not of the network. A sharper C4 (per-element cap boxes) should move the middle band towards the 118 behaviour, and that is testable.
   - The self-screening shares here use the wider grid, so they are higher than the `systems_*.json` values in the first table (old grid, other samples).

**What step 1 settles and what it does not.**
- *Settled, on four networks:*
  - a cheap, proven, per-outage quantity (`s_o`) ranks realized nonlinearity well;
  - the DC–AC gap does not;
  - `s_o` gives network-independent bounds on what can be screened out, at both ends.
- *Not settled:* a single network-level number that predicts savings. The middle band depends on the screening test, so `s_o` must be stated together with the test it predicts for. Four networks are too few to fit a predictor, and step 3 (the operating-point grid) supplies more cells.

## G.6 Operating-point grid, IEEE 118 and ACTIVSg200 (2026-11-25)

Script: `g3_grid.py` (`paper3_ac_screening/results/g3_grid_<case>.json`). There are 7 cells per network: λ ∈ {0.8, 0.9, 1.0, 1.1}, and at λ = 1.0 the variants `vset-` (generator setpoints −0.02 p.u.), `qload+` (reactive load ×1.5) and `redisp` (generators above the median +15%, below −15%). Topology is the same in every cell.

Each cell has:
- the step-1 indices;
- N-1 voltage screening: outage-induced violations of [0.94, 1.06] at PQ buses, and the polar linear model's misses (DC misses all of them by construction);
- C4 self-screening and pair coverage over all non-islanding pairs, for the default test (global box, terminal form, F1 gain) and for element boxes with the difference form (F.8), and their union.

Thermal counts are zero: these cases carry no binding ratings.

| cell | `s_o` p50 | share `s_o` < 0.1 | `e_ang_L` p50 | `e_ang_DC` p50 | pairs, default / element-difference / union | linear misses / AC violations |
|---|---|---|---|---|---|---|
| 118, λ 0.8 | 0.057 | 0.67 | 0.99% | 12.0% | 29.1 / 16.2 / 29.8% | 3 / 13 |
| 118, λ 0.9 | 0.067 | 0.63 | 1.16% | 12.2% | 25.7 / 13.4 / 26.1% | 2 / 15 |
| 118, λ 1.0 | 0.074 | 0.60 | 1.18% | 12.3% | 22.9 / 11.3 / 23.1% | 4 / 18 |
| 118, λ 1.1 | 0.079 | 0.59 | 1.40% | 13.1% | 20.3 / 10.2 / 20.6% | 3 / 24 |
| 118, vset- | 0.076 | 0.59 | 1.27% | 15.4% | 21.8 / 10.6 / 22.1% | 9 / 51 |
| 118, qload+ | 0.078 | 0.59 | 1.29% | 12.8% | 22.6 / 11.3 / 22.7% | 3 / 25 |
| 118, redisp | 0.081 | 0.56 | 1.33% | 12.2% | 20.4 / 10.3 / 20.7% | 5 / 19 |
| 200, λ 0.8 | 0.168 | 0.39 | 0.85% | 5.5% | 0.33 / 1.58 / 1.58% | 0 / 2 |
| 200, λ 0.9 | 0.202 | 0.36 | 0.91% | 4.8% | 0.26 / 1.23 / 1.24% | 0 / 0 |
| 200, λ 1.0 | 0.236 | 0.32 | 1.07% | 4.3% | 0.17 / 0.98 / 0.98% | 6 / 6 |
| 200, λ 1.1 | 0.260 | 0.29 | 1.22% | 4.2% | 0.15 / 0.81 / 0.82% | 25 / 28 |
| 200, vset- | 0.247 | 0.31 | 1.14% | 4.0% | 0.17 / 0.92 / 0.92% | 25 / 41 |
| 200, qload+ | 0.253 | 0.28 | 1.50% | 4.7% | 0.13 / 0.79 / 0.79% | 25 / 81 |
| 200, redisp | 0.239 | 0.29 | 1.14% | 4.7% | 0.13 / 1.07 / 1.07% | 6 / 6 |

**Rank correlation across the 7 cells of each network** (Spearman, 118 / 200):

| index | vs union pair coverage | vs element-difference self-screening | vs linear voltage-screening misses |
|---|---|---|---|
| `s_o` median | −0.93 / −0.93 | −0.95 / −0.93 | +0.41 / +0.94 |
| share `s_o` < 0.1 | +0.94 / +0.89 | +0.97 / +1.00 | −0.64 / −0.85 |
| `e_ang_L` median (realized nonlinearity) | −0.96 / −0.96 | −0.95 / −0.96 | +0.30 / +0.94 |
| `e_ang_DC` median (DC error) | −0.57 / **+0.61** | −0.50 / +0.46 | +0.30 / −0.76 |

**Findings.**
1. **Within a network, the outage contraction factor tracks the operating point.** The median contraction factor rises monotonically with load and with every stress variant. Pair coverage falls in step (Spearman −0.93 on both networks), and so does the realized nonlinearity. On ACTIVSg200 the index also predicts where the linear model starts missing voltage violations (+0.94): at λ = 1.1 and under the stresses it misses 25 outage-induced violations.
2. **DC error does not track it.** Its correlation with coverage has opposite signs on the two networks. On ACTIVSg200, DC error *falls* with load while nonlinearity rises. This confirms G.5's finding across operating points.
3. **Across networks the level is network-specific.** IEEE 118 and ACTIVSg200 do not overlap: share `s_o` < 0.1 is 0.56–0.67 against 0.28–0.39, and coverage 20–30% against 0.8–1.6%. So the two networks alone look monotone. But G.5 already showed PEGASE at 118-like `s_o` with far lower C4 coverage, so a single cross-network curve is not yet supported (G.7).
4. **The choice of test depends on the network.** Element boxes with the difference form multiply coverage by 5–8x on ACTIVSg200 in every cell, but halve it on IEEE 118. The union is never worse than either.

## G.7 Operating-point grid on all four networks (2026-11-25)

PEGASE 1354 and 2869 were run with the same 7 cells, indices and screening only (no C4; 100 seeded outages, the same in every cell of a network). No cell failed to solve.

| network | `s_o` median range over cells | Spearman: `s_o` vs realized `e_ang_L` | Spearman: DC error vs `e_ang_L` | Spearman: `s_o` vs linear misses | linear misses / outage-induced violations (all cells) |
|---|---|---|---|---|---|
| IEEE 118 | 0.057–0.081 | +0.96 | +0.50 | +0.41 | 29 / 165 |
| ACTIVSg200 | 0.168–0.260 | +0.96 | −0.57 | +0.94 | 87 / 164 |
| PEGASE 1354 | 0.047–0.074 | +0.86 | −0.93 | +0.35 | 7 / 59 |
| PEGASE 2869 | 0.067–0.126 | +1.00 | −0.57 | +0.92 | 30 / 83 |

The PEGASE medians come from a 100-outage sample, so they differ from the 300-outage values of G.5. Compare within a row, not across G.5 and G.7.

**Conclusions of steps 1–3.**
1. **The outage contraction factor works within every network tested.** It needs one single-outage inverse and no AC solve. Its median follows realized nonlinearity across operating points on all four networks (Spearman 0.86–1.00) and outage by outage within each (0.83–0.87, G.5). Where measured (IEEE 118, ACTIVSg200), it follows screened-out pair coverage (−0.93). It also follows where linear screening starts missing voltage violations (+0.35 to +0.94).
2. **The DC–AC difference is a different quantity.** Its relation to nonlinearity is inconsistent in sign across networks and mostly negative. It measures DC's model error (losses, flat voltage, no reactive power), which does not grow with nonlinearity and on three of the four networks shrinks as load grows.
3. **Across networks, `s_o` is a scale, not yet a calibrated predictor.**
   - *The ends of the scale are network-independent* (G.5): `s_o < 0.02` light, `s_o >= 0.25` never.
   - *The middle depends on the screening test.* With per-element boxes and the difference form (F.8) it moves towards IEEE 118's behaviour: ACTIVSg200's 0.05–0.1 band goes from 3/27 to 23/27 self-screening, PEGASE 1354's from 5/18 to 11/18.
   - *What is not yet supported* is one curve from a network-level summary of `s_o` to pair coverage. Pair coverage is bounded by a pair-level gain that the single-outage factor does not capture (F.8: ACTIVSg200 has about 2,000 self-screening pairs, but 144 pass).
4. **IEEE 118 is the easy case.** It has the most self-screening elements, the highest pair coverage, and DC error that is unusually large relative to nonlinearity. Conclusions drawn only on it would overstate transfer. That was the risk raised on 2026-11-25.

**Open next steps.**
- *The pair-level gain:* the interaction direction `zeta_k + zeta_j` and its profile floor. This is what binds pair coverage on every network once the singles are self-screening.
- *PEGASE C4 pair coverage on the grid:* expensive, so on sampled pairs. Done in G.11.
- *Thermal criteria:* they need ratings. These cases carry none that bind, and synthetic ratings exist only for IEEE 118 and ACTIVSg200 (`ac_ratings_*.json`).

## G.8 Generality: held-out networks with frozen parameters (2026-11-26)

**Question.** Is the proven reduction a general method, or one that works on the two networks it was developed on? Three properties need separating:

1. *Soundness* (a screened-out pair's bound holds). This is a theorem with no network-specific assumption (super-solution lemma, Woodbury bound on `G_p`, rigorous rounding). It holds within the model: fixed PV voltages with unlimited reactive power, one slack bus, fixed taps and shunts. It has to be tested, because the implementation could be wrong where the proof is right.
2. *Exactness of the bounding set.* This follows from soundness, because every remaining pair is evaluated. It is independent of coverage.
3. *Coverage* (the saving). It depends on the network and the operating point, and parameters chosen on IEEE 118 and ACTIVSg200 could be over-fitted.

**Protocol** (`paper3_ac_screening/scripts/g6_soundness.py`; `paper3_ac_screening/results/g6_soundness_<case>[_vdiff].json`).
- The exact test's parameters are frozen at `ACVoltageSearch.APRIORI[1]`, and nothing is tuned per case.
- Per network: at most 150 sampled elements (seed 0) and at most 4,000 of their non-islanding pairs.
- 7 cells per network: λ 0.8 / 1.0 / 1.1 / 1.2 as given, and `vset-`, `qload+`, `redisp` at λ 1.0.
- Soundness: up to 150 screened-out pairs per cell, each checked against a float64 Newton solve.
- Held out: IEEE 30, 39, 57, 300, RTS-24, PEGASE 89 (and PEGASE 1354, RTE 1888, still running). In sample: IEEE 118, ACTIVSg200.

**Soundness: 0 violations** in every cell that ran so far: 57 terminal-form cells plus 40 difference-form cells, 9,783 screened-out pairs checked in all. Newton converged on every screened-out pair. Per cell, the worst ratio of the true remainder to its bound lies between 0.19 and 0.97 (the highest on IEEE 118 and PEGASE 1354), so the bounds are tight on some pairs, not vacuous. One cell failed: IEEE 300 `redisp`, whose base power flow has no solution (no operating point to evaluate).

**Coverage at λ 1.0** (share of sampled pairs screened out; self-screening: share of elements whose single-outage quantities pass alone):

| network | buses | self-screening | terminal | difference | trend over λ 0.8 → 1.2 (best form) |
|---|---|---|---|---|---|
| IEEE 39 | 39 | 0.31 | 0.7% | 3.0% | 5.5% → 1.2% |
| IEEE 57 | 57 | 0.20 | 0.3% | 2.0% | 4.4% → 1.0% |
| IEEE 30 | 30 | 0.74 | 13% | 18% | 23% → 12% |
| RTS-24 | 24 | 0.84 | 30% | 22% | 38% → 19% |
| PEGASE 89 | 89 | 0.49 | 20% | 49% | 54% → 43% |
| IEEE 300 | 300 | 0.49 | 9.2% | 17% | 26% → 7.3% |
| IEEE 118 (in sample) | 118 | 0.93 | 66% | (43%, F.11) | 73% → 59% |
| ACTIVSg200 (in sample) | 200 | 0.30 | 3.4% | (19.6%, F.12) | |
| PEGASE 1354 | 1354 | 0.65 at λ 0.8 | 37% at λ 0.8 | 86.7% (G.11, direct test alone) | 91.8% → 79.5% (G.11) |
| PEGASE 2869 | 2869 | 0.90 (G.11) | | 81.0% (G.11, direct test alone) | 89.2% → 74.5% (G.11) |

**Findings.**
- *Soundness generalizes:* no violation across 9 networks, 4 load levels and 3 dispatch / voltage variants.
- *Coverage does not, and it should not be expected to.* It ranges from 1% to 66% at nominal load. It falls with loading in every network, and within a network the dispatch and voltage variants move it less than load does. The low-coverage networks (IEEE 39 and 57) are low because their single outages really are nonlinear: the elements that are self-screening have median realized nonlinearity 0.0006 against 0.004 for the rest on IEEE 39, and enlarging the cap box (0.2/0.05 to 0.8/0.25) changes nothing. Coverage is a property of the network, which the index of G.5–G.7 is meant to predict, not a tuning artifact.
- *The F.12 changes transfer:* the Neumann profile raises coverage on every held-out network, and more rounds than 4 add nothing on any of them (`g7_panel.py`, `g7_panel_neumann.json`).
- *Over-fitting found, and fixed:* the terminal form chosen on IEEE 118 is the worse form on 6 of 8 networks; the difference form gains up to 2.5× (PEGASE 89). `ACVoltageSearch.APRIORI` now carries the exact test in both forms, and each pair takes the better one.

**Edge cases still to test** (none of them a gap in the proof, but each one a gap in the tested model or in the scale):
- *Generator reactive limits (PV→PQ switching).* Not modelled, neither in the screening test nor in the brute-force reference. Planning-grade N-1-1 voltage studies enforce them, and many post-contingency voltage violations come from units at their Q limit. This is the main gap in scope.
- *Near the loadability limit.* The test degrades smoothly (it stops screening pairs out), but high stress is where pairs without an AC solution concentrate.
- *Branch quirks:* negative reactances (IEEE 300 has them: passed), series compensation (the SSO repo's planted lines), phase shifters, near-zero impedances, parallel circuits.
- *Near-islanding pairs:* coupling `c` → 1; these are refused, not wrongly screened out, and fall back to evaluation.
- *Scale:* setup cost on PEGASE 1354 is about 20 min per cell with 150 elements; the full element set at 2,000+ buses needs the cost reduced.

## G.9 Generator reactive limits (2026-11-26)

G.8 named generator Q limits as the main scope gap: every screening test and the reference used the fixed-PV model. Here I measure how much that matters and add the limits to the test.

**Reference with limits** (`p6bound/nonlinear/qlim.py`):
- `bus_qlim` gives the bus injection limits (generator limits minus the reactive load);
- `newton_qlim` wraps rectangular Newton in the usual outer loop: PV → PQ at the violated limit, worst violation first; back to PV when the voltage crosses the setpoint;
- `ACCase(qlim=True)` re-solves the base with limits, so every model built on it is the switched model. `pv_all` and `held` record the generator buses and the buses held at a limit.

**How much the limits bind** (`g9_qlim.py`; 300 sampled non-islanding pairs per cell):
- *Base.* Violations are counted in the fixed-PV pandapower base that every study so far used. `held` and `Δv base` refer to that base re-solved with limits.
- *Pairs.* Each pair is solved from the limited base twice: with the base's types held fixed, and with switching.

| network | λ | base Q violations / PV buses | held after re-solve | Δv base (max) | pairs where the pair switches a further bus | PQ Δv median / max | pairs with Δv > 0.01 |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 0.8 | 13 / 53 | 17 | 0.010 | 59% | 0.003 / 0.064 | 42 |
| IEEE 118 | 1.0 | 6 / 53 | 6 | 0.009 | 57% | 0.002 / 0.055 | 14 |
| IEEE 118 | 1.2 | 2 / 53 | 2 | 0.012 | 87% | 0.002 / 0.102 | 54 |
| IEEE 39 | 1.0 | 1 / 9 | 1 | 0.001 | 97% | 0.003 / 0.090 | 36 |
| IEEE 57 | 1.0 | 0 / 6 | 0 | 0 | 44% | 0.002 / 0.096 | 16 |
| IEEE 30 | 0.8–1.2 | 0 / 5 | 0 | 0 | 0% | — | 0 |
| RTS-24 | 1.0 | 6 / 10 | 5 | 0.080 | 98% | 0.004 / 0.054 | 67 |
| PEGASE 89 | 1.0 | 0 / 11 | 0 | 0 | 57% | 0.004 / 0.055 | 37 |
| IEEE 300 | 0.8 | 14 / 68 | 16 | 0.039 | 60% | 0.003 / 0.084 | 48 |
| PEGASE 1354 | 1.0 | 19 / 259 | 25 | 0.027 | 61% | 0.001 / 0.067 | 23 |
| ACTIVSg200 | 0.8 | 16 / 37 | 17 | 0.017 | 77% | 0.000 / 0.026 | 4 |

Full table: `paper3_ac_screening/results/g9_qlim_<case>.json`.

Findings:
1. **Limits are the norm, not an edge case.**
   - The fixed-PV base already violates them on 7 of 9 networks.
   - From a limited base, 44–98% of pairs switch at least one more generator (IEEE 30 is the exception: none bind).
   - The PQ voltage error of the fixed-type model is median 0.1–0.4%, but up to 0.05–0.13 p.u.
   - 5–25% of pairs move by more than 0.01 p.u.
2. **Some bases have no limited solution.** These cells are recorded as failed:
   - IEEE 300 at λ ≥ 1.0;
   - PEGASE 89 and PEGASE 1354 at λ = 1.2;
   - ACTIVSg200 at λ ≥ 1.1.
3. **ACTIVSg200 data caveat.**
   - pandapower's `case_illinois200` has generator limits that its own base solution violates at 28 of 37 PV buses. An example: Qmax 0.55 MVAr against 2.7 MVAr produced.
   - With limits at λ = 1.0 every generator is held, the base moves by 0.16 p.u., and a third of the pairs have no solution.
   - So under limits this case is not a sensible base. Its fixed-PV results stand as results for the fixed-PV model only.

**Proposition G1 (Q-consistency of a screened-out pair).** Take a case built with `qlim=True`, and a pair screened out by Proposition F7 with box `|y| <= t <= B`, remainder bound `r >= |y - y^L_p|` on every edge coordinate, and `|y^L_p - yhat| <= iota`. For each PV bus `i`, let `h_i` be the gradient of the branch reactive flows at `i` in edge coordinates (terminal formulas at the base point). Then
`Q_i in Q_i(0) - sum_{o in pair} Q_{o,i}(0) + h^p_i . yhat +- (|h_i| . (iota + r) + R_i)`,
where:
- `h^p_i` is `h_i` without the pair's branches;
- `R_i` is the second-order term of the branches at `i`, from the terminal-coordinate interval Hessians on `B` at `|y| <= t`.

If every PV bus's interval lies in `[qlo_i, qhi_i]`, and every held bus stays on the correct side of its setpoint (`v <= Vset` when held at `qhi`), then the enclosed fixed-type solution is a solution of the limited model, and no generator changes type.

*Proof.* Taylor expansion of each branch flow to second order with the Lagrange remainder bounded by the interval Hessian on the box. The voltage magnitude at a PV bus is fixed, so the shunt term is constant. A switched-model solution that satisfies every complementarity condition solves the limited model. ∎

Pairs that fail the check are not claimed either way; they go to evaluation.

*Implementation:* `qlim.QCheck` (on `APriori.pair_direct(..., full=True)`).

*Validation* (`g10_qcheck.py`, IEEE 118, λ = 1.0, limited base, 1,500 sampled pairs, 150 Newton-checked):
- the direct test screens out 77.1% of pairs, and 28.3% are also Q-consistent;
- 0 voltage-bound violations and 0 Q-enclosure violations;
- none of the 58 checked Q-consistent pairs switches a generator under `newton_qlim`;
- 61 of the 92 inconsistent ones do switch. The check is conservative by about a third.

**What this changes.**
- The fixed-PV results of Parts F and G remain correct for the fixed-PV model.
- A claim about N-1-1 voltage security with limits needs:
  - (i) the limited base;
  - (ii) the Q check on every screened-out pair;
  - (iii) an evaluation that handles switching for the pairs that fail it. This means Newton with switching, then a rigorous enclosure of the switched model and the same consistency check; its uniqueness is weaker than the fixed-type test's.
- (iii) is the next step for Part F.

## G.10 Invariance of the outage contraction factor (2026-11-27)

G.1 (point 3) left open whether `s_o` depends on the choice of units, which is Dobson's objection to the normal-form nonlinearity indices.

**Setting.** For outage `o`, Theorem C3 iterates `t = a + |E J_o^-1| Rbar(t)` on the edge-coordinate box `t`, with `a = |y^L_o|`. `Rbar(t)` is the per-equation majorant of the second-order mismatch, a sum of terms `c_AB t_A t_B` with `c_AB >= sup |d^2 F / dy_A dy_B|` over the box. `N(t)` is its Jacobian in `t` (nonnegative). The contraction factor is `s_o = rho(L)`, the spectral radius of `L = |E J_o^-1| N(t)` at the converged box. `Polar.enclose` reports the Collatz–Wielandt bound `max_i (L w)_i / w_i >= rho(L)` along a Perron-type vector `w`.

**Proposition G2 (diagonal rescaling).** Rescale the coordinates by positive diagonal matrices, with the physical power flow unchanged: edge coordinates `y -> D y`, state `x -> C x`, equations `F -> S F` (per-unit bases, units of angle or magnitude, per-bus power bases). Let the majorant be built from the Hessian bounds in the new coordinates, and the box be the image `t -> D t` of the old one. Then `L -> D L D^-1`. So `s_o`, the existence test `s_o < 1`, and the relative remainder `rho_m / |y^L_m|` (candidate G-ρ) are unchanged, and the remainder vector transforms as `rho -> D rho`.

*Proof.*
- *Majorant.* `d^2 F' / dy'_A dy'_B = S d^2 F / dy_A dy_B / (d_A d_B)`, so `c'_AB = S c_AB / (d_A d_B)`. With `t' = D t`, each term `c'_AB t'_A t'_B = S c_AB t_A t_B`, so `Rbar'(t') = S Rbar(t)` and `N'(t') = S N(t) D^-1`. The trigonometric maxima of C.6 depend only on the physical angle interval, which is the same.
- *Inverse.* `J' = S J C^-1` and `E' = D E C^-1`, so `E' J'^-1 = D (E J^-1) S^-1`. For positive diagonal matrices, `|D A S^-1| = D |A| S^-1`.
- *Product.* `L' = D |E J^-1| S^-1 S N D^-1 = D L D^-1`, a similarity, so `rho(L') = rho(L)`. The fixed point maps the same way: `t' = D t` solves the new iteration, and `rho' = D rho`. ∎

**What it does not cover.**
- *Non-diagonal linear changes.* The terminal form `(theta_b, v_f, v_t)` and the difference form `(theta_b, v_f, d_b)` are related by a non-diagonal map (`d_b = v_f - v_t`). They give different majorants, and so different `s_o`.
- *Nonlinear reparameterizations,* such as polar against rectangular.
- *The box.* `s_o` is evaluated on the converged box, which is itself coordinate-covariant. A different box (another cap, another operating point) gives another value.
- *Rounding.* The rigorous mode adds the inverse-defect term `rr (zhat . v) Erow` (Lemma R1). Its column maximum `zhat` is not covariant, so the reported value is invariant only up to that term, which is at the level of `u cond(J)`.

**Numerical checks** (`g11_invariance.py`; IEEE 118, λ 1.0, all 177 non-islanding single outages; `paper3_ac_screening/results/g11_invariance_case118.json`):
1. *Power base 100 → 1000 MVA,* end to end through pandapower. This is a uniform equation scaling, `S = I / 10`. `s_o` changes by at most 1.3e-10 relative (the fixed-point tolerance), with median 0.0740 in both.
2. *Reported value against the Perron root.* For 8 sampled outages, `L` was formed column by column. The reported bound lies above `rho(L)` on all of them: within 1.6% on six, 4.6% on k = 9, 14% on k = 2. One of the eight (k = 89) does not contract at all. A random positive diagonal `D` (log-normal, σ = 2) changes `rho(D L D^-1)` by at most 3e-15 relative.
3. *Terminal against difference form.* The `s_o` ratio (difference / terminal) has p10 0.69 and p90 1.86: a non-diagonal change of coordinates moves `s_o`, as stated.

**Consequence for Part G.** The outage contraction factor is a property of the network, the operating point and the chosen edge coordinates (terminal, difference, or the per-branch better of the two). It does not depend on units or per-unit bases. Reporting it therefore needs the coordinate form stated, not the units.

## G.11 The PEGASE grid with the current test (2026-11-29)

*Why.* G.7 ran PEGASE 1354 and 2869 on the operating-point grid for the indices only; the C4 pair coverage on
PEGASE was open ("expensive, so on sampled pairs"), and G.8 had one PEGASE 1354 cell (37% at λ 0.8, terminal form,
scan plus direct). The F.8 box study of PEGASE 2869 had also hit its time limit in the difference form.

*Protocol.* `g6_soundness.py <case> form=vdiff scan=0` (G.8's protocol, frozen parameters `APRIORI[1]` in the
difference form with the dense bound; 150 sampled elements, 4,000 of their non-islanding pairs, 7 cells, 150 Newton
checks per cell). `scan=0` is new: the direct test alone on every pair, as the end-to-end pipeline and the search
use it (H.9, H.12), and the soundness check compares Newton with the interval that pipeline excludes on
(|Vm − Vm0 − ŷ| ≤ ι + bound). On PEGASE 1354 at λ 0.8 the scan tier in front adds nothing (91.825% screened out
with it and without it) and costs 1,577 s against 436 s per cell. The pair-connectivity check now uses the bridges
of G − k instead of a graph copy per pair (PEGASE 2869: 990 s → under 5 min for the sampling).

*Results.*

| network | cell | λ 0.8 | λ 1.0 | λ 1.1 | λ 1.2 | vset− | qload+ | redisp |
|---|---|---|---|---|---|---|---|---|
| PEGASE 1354 | pairs screened out | 91.8% | 86.7% | 85.2% | 79.5% | 85.4% | 84.3% | 84.6% |
| | self-screening elements | 0.96 | 0.93 | 0.93 | 0.90 | 0.93 | 0.93 | 0.93 |
| | worst bound ratio | 0.976 | 0.968 | 0.974 | 0.991 | 0.965 | 0.982 | 0.964 |
| PEGASE 2869 | pairs screened out | 89.2% | 81.0% | 77.4% | 74.5% | 79.6% | 75.7% | 75.1% |
| | self-screening elements | 0.95 | 0.90 | 0.89 | 0.86 | 0.90 | 0.87 | 0.87 |
| | worst bound ratio | 0.975 | 0.984 | 0.978 | 0.976 | 0.981 | 0.985 | 0.979 |

- *Soundness:* 0 violations in 2,100 Newton checks (1,050 per network); Newton converged on every screened-out
  pair checked.
- *Coverage* is now high on both PEGASE networks: 81–87% at nominal load. With the configuration of G.8
  (terminal form, global boxes, scan then direct), PEGASE 1354 had 37% at λ 0.8 and 28% at λ 1.0. It falls with load (by 12–15 points from λ 0.8 to 1.2), and the dispatch and
  voltage variants move it less than load, as on every other network (G.8).
- *Time per cell:* 4–7 min on PEGASE 1354 and 11–22 min on PEGASE 2869 (150 elements, 4,000 pairs, 4 threads,
  setup included).

*The F.8 row for PEGASE 2869* (`g2_boxes.py case2869pegase n=40`, 1,090 s for the difference form): self-screening
elements, global box (terminal) 11, element boxes (terminal) 15, element boxes (difference form) **22** of 40; the
union of the forms is 22. By `s_o` band: below 0.02, 8 / 8; 0.02–0.05, 7 / 7; 0.05–0.1, 3 / 4; 0.1–0.25, 4 / 13;
0.25 or more, 0 / 8. As on ACTIVSg200 and PEGASE 1354, the difference form with per-element boxes moves the middle
band toward IEEE 118's behaviour, and the ends of the `s_o` scale hold (G.5).

*What this changes in G.8.* The PEGASE row was the open one ("running"). PEGASE 1354 and 2869 are now held-out
networks with full grids, both sound. Their coverage is in IEEE 118's range (83.2% of all pairs at λ 1.0 in
the end-to-end benchmark, H.9), not ACTIVSg200's.
