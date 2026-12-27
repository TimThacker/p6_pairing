# rev5: voltage criteria on equal footing with thermal (low-rank outage models and the energy model)

Oct. 6–7, 2026. Copied from the project note `revision_rev5_voltage_stamp.md`. In this note, "stamp" is the working name that the paper later replaced with **branch term**, and "stamp model" became **low-rank outage model**. Theorem numbers here are those of the rev5 draft. The submitted manuscript renumbers them (see `paper1_linear_bounding_sets/guide/00_reading_guide.md`). Background: `paper1_linear_bounding_sets/notes/voltage_exact_investigation.md`.

## Why
- Rev4 described the voltage sets as candidate lists and the thermal sets as exact. Both are exact for their linear model, and neither bounds AC. Rev5 makes the same claim for both.
- The theoretical gap for voltage came from how the model was formulated. Rev5 replaces both earlier voltage models with one that has the same algebraic structure as the DC model.

## What changed in the paper
- **Title.** "Exact Minimum Bounding Sets for NERC P6 (N-1-1) Thermal and Voltage Contingency Analysis in Linear Network Models". It was later reframed, see the addenda.
- **Abstract, introduction and contributions.** Thermal and voltage are covered alike. Contribution 4 became the class of low-rank outage models plus the energy model.
- **Section V, rewritten.**
  - Definition 2 (low-rank outage model), with DC as a member.
  - Pair formula Δz = H⁻¹U K⁻¹ z and an exact collapse test, the inertia of K_O (Haynsworth).
  - Coupling and interaction:
    - c_kj < 1 for positive semidefinite branch terms when the pair does not collapse the model;
    - interaction bound c/(1−c)·‖γ‖‖s‖ and pair bound ‖γ‖‖s‖/(1−c);
    - the constant is tight;
    - the bound is made separable with the AM–GM inequality.
  - A remark explains why DC gets the sharper c/√(1−c) and the coupling budget. In DC the system matrix is exactly the sum of its branch terms, which gives a Gram structure.
  - Section V-B, the energy model:
    - rectangular coordinates, with W = −½VᴴBV − Σ Pθ − Σ Q ln|V|;
    - base losses held as fixed injections;
    - voltage-controlled buses handled by tangent coordinates;
    - one Newton step from the base gives a low-rank outage model.
  - Definiteness: H is congruent to the lossless polar Jacobian in (θ, ln|V|).
  - A paragraph on why the power-mismatch linearization and the decoupled B″ model fall outside the class.
  - Line charging makes branch terms indefinite. c < 1 is then checked rather than guaranteed.
  - The search for voltage criteria: AM–GM weak scores, with caps from the coupling theorem.
- **Section VIII voltage results.** Table II now covers the energy model on five systems.
- **AC section.** Table III is a three-model comparison: the energy model, the power-mismatch linearization and the decoupled model. A near-collapse paragraph was added.

## Numbers (energy model, λ = 1.0, ε = 0.02, charging removed with the line)

| System | Violated | \|S*\| | Strong | Pairs solved | Reduction | Search / brute (s) | Mismatches |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 34 | 25 | 25.1% | 28% | 168 | 0.4 / 0.2 | 0 |
| ACTIVSg200 | 119 | 25 | 42.6% | 5% | 259 | 0.3 / 0.2 | 0 |
| PEGASE 1354 | 418 | 162 | 3.8% | 18% | 3,273 | 22.8 / 61.6 | 0 |
| ACTIVSg2000 | 1,205 | 532 | 6.4% | 3% | 23,680 | 68.3 / 427.2 | 0 |
| PEGASE 2869 | 960 | 344 | 1.7% | 12% | 14,690 | 117.9 / 1,181.8 | 0 |

- **Units.** The reduction is counted in pairs × PQ buses, the paper's conservative unit. Counting pairs × criteria gives about twice as much (330–47,000).
- **Smallest eigenvalue of H:** 0.011 to 0.198.
- **Cosines:** median 0.0004–0.014; 99th percentile 0.03–0.56.
- **Bound check (about 2.4e10 pair–bus combinations).** No violations beyond rounding. The two exceptions are on PEGASE 2869, at 1e-13 p.u., for pairs with c ≈ 1e-16 (`paper1_linear_bounding_sets/study/chk2869.py`). The largest ratio was 0.96 on the small systems and above 0.999 on the large ones.
- **Collapse test.**
  - Nothing flagged on IEEE 118, ACTIVSg200 and PEGASE 2869.
  - PEGASE 1354: one single outage (branch 75) with its 1,427 pairs, plus the pair 430+431.
  - ACTIVSg2000: 12 pairs, all with c > 1.
  - AC Newton from the base fails for every flagged outage.
- **AC (IEEE 118).** Over two loadings the energy model misses 6 of 53 AC voltage violations, the power-mismatch linearization 10 and the decoupled model 26.

## Addendum: recommended route to AC, and the remainder check
- **AC value = energy-model value + remainder.** Because the network part of W is exactly quadratic, the remainder comes only from the bus-local load and voltage-control terms.
- **What a remainder bound would buy.** A bound on the remainder in the pair quantities would let the search exclude AC pairs, with the per-pair guarantee certifying the rest. A fitted ranking can order verification but cannot certify the pairs it skips.
- **The check** (`remainder_check.py`, `paper1_linear_bounding_sets/results/remainder_check_118.json`). Rank correlation with the worst-bus error:

  | Quantity | λ = 0.8 | λ = 1.0 |
  |---|---|---|
  | c_kj alone | 0.15 | 0.16 |
  | ‖s‖/μ (a priori) | 0.45 | 0.49 |
  | Predicted step size (needs the pair solve) | 0.56 | 0.58 |

- **By decile of the proxy.** The median error rises from 3e-4 to 5e-3 and 8e-3 p.u.
- **The near-collapse pair** ranks 9th and 7th of 15,502.
- **An envelope** err ≤ a(‖s‖/μ)² with a ≈ 0.18 is about 30× loose at the median.

## Addendum: scope and title
- **Scope.** Only N-1-1 sequences of two branch outages (circuits and transformers) are treated. Shunt devices and DC poles are not.
- **Title.** "… N-1-1 Branch Contingencies Under Thermal and Voltage Limits in Linear Network Models". NERC P6 is kept as context for adjustments between contingencies and for the R3.4 rationale.

## Addendum: presentation
- **Known algebra is cited, not re-derived:**
  - the projector (Lyons 2003);
  - the pair formula (Güler 2007, Kaiser 2020);
  - the cycle-space form (Ronellenfitsch 2017);
  - Haynsworth inertia;
  - Woodbury;
  - the threshold algorithm (Fagin et al. 2003).
- **Wording.** "Emergency rating" became "rating", and contributions 4 and 5 were split.
- **Ranking rules.** The theorem was removed in favour of a citation to Kaiser et al. 2020 plus Fig. 1.
- **Terminology.** "Stamp" was removed: first replaced by "element matrix", then by **"branch term"**.
- **Length.** 10 pages, with all case studies, four figures and three tables.
