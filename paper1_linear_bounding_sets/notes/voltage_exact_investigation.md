# Exact P6 voltage sets in linear models: why rev3 fell short, and a model that fixes it

Timothy N. Thacker. Oct. 6, 2026. Investigation note; nothing in the paper has been changed yet.

New code: `code/emodel.py`, `code/esearch.py`, `code/estudy.py`, `code/ethermal.py`. New results: `results/eres_*.json`, `results/estudy_118.json`, `results/ethermal_118.json`.

## 1. Short answer

- **The voltage answers were already exact within each linear model.** In rev3 the search matched brute force on every voltage run in both the decoupled and the linearized AC model. Rev4 demoted voltage because those sets do not bound AC voltages. The DC thermal sets do not bound AC flows either (the AC loading of the DC worst pair can be 21% below the AC worst, per the study report). Both claims are exact for the model and not for AC. The difference in rev4's wording is not supported by the results.
- **What voltage really lacked was the structure that thermal has.** The accurate voltage model (rev3 linearized AC) has no a priori interaction bound: ‖Γ‖ ≥ 1 for 25% of IEEE 118 pairs, so the search had to solve every pair's 8×8 system first. The model with an a priori bound (decoupled B″) misses about half of the AC violations.
- **The cause is the formulation, not the physics.** An a priori bound like the DC one needs two things:
  1. a symmetric positive definite base matrix;
  2. outage stamps that are positive semidefinite and contain the injection the outage releases.

  Rev3's linearized model is Newton's method on the *power-mismatch* equations, which is not symmetric even without losses. The decoupled model is symmetric, but in voltage-magnitude coordinates the released injection lies outside the stamp, which is where its extra η terms come from.
- **The fix:** take one Newton step on the *gradient of the lossless network energy in rectangular coordinates*. In that form the network part is exactly quadratic, so every branch outage removes a constant positive semidefinite rank-2 stamp, and the released injection is that stamp applied to the base voltages. The model then belongs to the same algebraic class as the DC model. The pair formula, the cosine less than 1, the separable a priori interaction bound and the exact search all carry over to voltage criteria, and to thermal criteria in the same model.
- **Numerical check.** On IEEE 118, ACTIVSg200 and PEGASE 1354:
  - 0 search mismatches against brute force, including tie sets;
  - 0 violations of the a priori bound over every pair and every PQ bus;
  - a 330–5,700× reduction in pair–bus evaluations;
  - only 5–28% of pairs ever solved.

  Against AC on IEEE 118, the new model misses 6 of 53 AC voltage violations over both loadings; the rev3 linearized model misses 10 and the decoupled model 26.

## 2. What went wrong, precisely

Three different things were being called "exact":

| Sense | Thermal (DC) | Voltage, decoupled | Voltage, rev3 linearized |
|---|---|---|---|
| Search returns the model's exact S* | Yes (proved; 0 mismatches) | Yes | Yes |
| A priori separable interaction bound (no per-pair solve) | Yes (Prop. 3) | Yes (Prop. 6), with extra η terms and no budget theorem | **No.** ‖Γ‖ median 0.41, ≥ 1 for 25% of pairs |
| S* bounds AC | **No** (understates by up to 21%) | No (misses 26 of 53) | No (misses 10 of 53) |

Row 3 is the same for thermal and voltage, and no linear model can change it. Row 2 is what separates thermal from voltage, and it is a property of how the linear model is written.

**Why the rev3 linearized model has no cosine.** Rev3 linearizes F(x) = S(x) − S_spec in rectangular coordinates. For a lossless network, F is related to the gradient of an energy function W by ∇W = T(x)ᵀF, where T is the Jacobian of (θ, ln V) with respect to x, which is not orthogonal. Rev3 therefore works with J_F = T⁻ᵀ·Hess W at the base, a non-symmetric rescaling of a symmetric matrix. Its normalization Γ = (I − G_kA_kk)⁻¹G_kA_kj is one-sided, and nothing confines it below 1.

**Why the decoupled model needs η terms.** The B″ stamp is v_o v_oᵀ, but the released reactive injection g_o has a common-mode part (line charging and reactive losses) that is not along v_o. The DC pair algebra closes because the released injection b_o a_o (a_oᵀθ_b) lies in the stamp's range. In the decoupled model it does not.

## 3. The approach: linear models with positive semidefinite stamps

### 3.1 The class

A linear outage model in this class has:
- a symmetric base matrix A ∈ ℝⁿˣⁿ with A ≻ 0;
- for each element o, a stamp U_o Σ_o U_oᵀ, with Σ_o diagonal and nonsingular, and a fixed vector z_o;
- for an outage set O,

  A₋O Δz = U_O Σ_O z_O, with A₋O = A − U_O Σ_O U_Oᵀ;
- monitored quantities that are linear functionals ℓᵀΔz.

The released injection U_O Σ_O z_O lies in the range of the stamp by construction.

- **DC is in the class.** A is the grounded Laplacian, U_o = a_o, Σ_o = b_o and z_o = a_oᵀθ_b. The part of A not covered by stamps is zero, which is what makes Π a projector and gives the sharper DC constants.
- **The energy model (§3.4) is in the class**, with voltage magnitudes and branch flows as the functionals.

### 3.2 Theorem A (pair formula and exact collapse test)

Let M_O = Σ_O⁻¹ − U_Oᵀ A⁻¹ U_O, an (r_k + r_j)-dimensional matrix.

(i) In(M_O) = In(Σ_O) + In(A₋O) − (n, 0, 0). Consequently A₋O ≻ 0 if and only if In(M_O) = In(Σ_O), and A₋O is singular if and only if M_O is.

(ii) If M_O is nonsingular, then Δz^O = A⁻¹ U_O M_O⁻¹ z_O.

*Proof.* (i) Apply the Haynsworth inertia formula to N = [A, U; Uᵀ, Σ⁻¹] by eliminating each diagonal block in turn: In(A) + In(M_O) = In(N) = In(Σ⁻¹) + In(A − UΣUᵀ), with In(A) = (n, 0, 0) and In(Σ⁻¹) = In(Σ). (ii) A₋O A⁻¹U M⁻¹ z = (U − UΣUᵀA⁻¹U) M⁻¹ z = UΣ(Σ⁻¹ − UᵀA⁻¹U) M⁻¹ z = UΣz, and A₋O is invertible by (i). ∎

So the collapse test of the linear model is an inertia count on an 8×8 matrix, and the pair formula needs one 8×8 solve.

### 3.3 Theorem B (cosine and interaction bound)

For an element with A₋o ≻ 0, write M_oo = V_o Λ_o V_oᵀ and define:
- N_o = V_o |Λ_o|^{-1/2} V_oᵀ and J_o = V_o sign(Λ_o) V_oᵀ (J_o = I for a positive semidefinite stamp);
- s_o = N_o z_o, the outage stress;
- γ_o = N_o U_oᵀ A⁻¹ ℓ, the exposure of the monitored quantity;
- G_kj = −N_k U_kᵀ A⁻¹ U_j N_j and c_kj = ‖G_kj‖₂.

Then N_O M_O N_O = C = [J_k, G; Gᵀ, J_j], and:
- ℓᵀΔz^{kj} = γᵀ C⁻¹ s;
- ℓᵀΔz^{o} = γ_oᵀ J_o s_o.

(a) **Cosine.** If Σ_k, Σ_j ≻ 0 and A₋k, A₋j, A₋kj ≻ 0, then c_kj < 1. It is the cosine of the smallest principal angle between the two stamps in the A⁻¹ geometry.

(b) **Interaction bound.** Whenever c = c_kj < 1, for any signature:
- |ℓᵀ(Δz^{kj} − Δz^k − Δz^j)| ≤ (c/(1−c)) ‖γ‖ ‖s‖;
- |ℓᵀΔz^{kj}| ≤ ‖γ‖ ‖s‖/(1−c);
- for every t > 0, ‖γ‖‖s‖ ≤ ½ Σ_{o∈{k,j}} (t‖γ_o‖² + ‖s_o‖²/t). This is separable, which is what the search needs.

(c) **Tightness.** The constant c/(1−c) cannot be improved for given c when γ and s are unconstrained.

*Proof.* (a) C ≻ 0 by Theorem A(i), and a positive definite matrix with identity diagonal blocks has an off-diagonal block of norm less than 1.

(b) With J = diag(J_k, J_j), which is symmetric and orthogonal, and G̃ the off-diagonal part, C = J(I + JG̃) and ‖JG̃‖ = c. Then C⁻¹ − J = −(I + JG̃)⁻¹ J G̃ J, whose norm is at most c/(1−c), and ‖C⁻¹‖ ≤ 1/(1−c). The last inequality is the arithmetic–geometric mean inequality.

(c) Take J = I, and γ = s along the eigenvector of C for the eigenvalue 1 − c. ∎

**Comparison with DC.** In DC the remainder A − Σ stamps is zero, so the normalized stamps have a Gram representation. That gives the sharper c/√(1−c) and the coupling budget. In the energy model the remainder is indefinite (on IEEE 118 its smallest eigenvalue is −2.1, from the constant-power loads and the capacitive shunts). Without a Gram representation c/(1−c) is the correct constant, and the measured worst ratio of 0.9998 shows it is nearly reached. There is no budget theorem, but the strong set is still found a priori from c_kj, at one 4×4 product per pair and with no solve, the same cost as the DC cosines.

### 3.4 The energy model (lossless linear AC, rectangular, symmetric)

- **Network energy.** Let x = (e, f), and let Y_ll be Ybus with every series admittance replaced by j·Im(y) and all conductances removed (bus G_s, transformer G). Let B̂ = −j·Y_ll, which is Hermitian, including phase shifters. Then w(x) = −½ VᴴB̂V, a real quadratic form. A branch contributes w_o = ½ b_o |V_f/τ − V_t|² minus its charging term.
- **Energy function.** W(x) = w(x) − Σ_{i≠slack} P_i θ_i(x) − Σ_{i∈PQ} Q_i ln|x_i|, where (P_i, Q_i) are the lossless-network injections at the solved AC base. These are the AC injections with each bus's base conductance losses held fixed. ∇_{θ, lnV} W is then the lossless power-flow mismatch, and the AC base point x_b is a critical point. This was checked to 6e-10 by finite differences on IEEE 118.
- **Voltage-controlled (PV) buses.** The constraint |x_i| = V_i is handled with the multiplier μ_i = −Q_i(x_b)/V_i². The free coordinates z are (Δe, Δf) at PQ buses and the tangential displacement at PV buses. A = Pᵀ ∇²L(x_b) P.
- **Outage.** W₋O = W − Σ_o w_o. The Hessian K_o of w_o is constant: positive semidefinite rank 2 for the series part, negative semidefinite for the charging part. One Newton step from x_b gives A₋O Δz = Pᵀ Σ_o K_o x_b. Factoring K_o = U Σ Uᵀ puts this in the class with z_o = Uᵀx_b.
- **Monitored quantities.** Voltage: ΔV_i = Re(V̄_i Δx_i)/|V_i|. Thermal: the linearized branch P and Q at each end, using the true lossy branch admittance.
- **Why A ≻ 0 is expected.** At the base, A is congruent to the lossless polar Jacobian in (θ, ln V), which is symmetric (verified: asymmetry 1e-8, both positive definite on IEEE 118). A can therefore lose definiteness only where the power-flow Jacobian becomes singular, at a saddle-node. It was positive definite in every case and loading run here; the smallest eigenvalues were 0.198, 0.149 and 0.092.
- **Rectangular coordinates are essential.** In polar coordinates the same model is symmetric, but the branch Hessian picks up curvature terms. The stamp is then neither constant nor semidefinite, and the released injection is no longer in its range.
- **Line charging.** An outage that also removes the line's charging (the physical model) makes the stamp indefinite. Theorem B(b) still applies, but c < 1 is no longer guaranteed; it is checked a priori, and pairs with c ≥ 1 go to the strong set. With "series-only" outages (charging left connected) the stamps are positive semidefinite and Theorem B(a) applies. Both variants were run. PEGASE 1354 has no branch charging in its pandapower data, so the two variants coincide there.

## 4. Numerical validation

All runs used limits of 0.95/1.05 p.u. at PQ buses, excluded criteria already violated in the base case, ε = 0.02 unless stated, and the variant with charging removed unless stated.

### 4.1 Structure and the a priori bound (all pairs × all PQ buses)

| System, λ | Smallest eigenvalue of A | Pairs (PD) | Cosine median / p99 / max | Bound violations | Worst bound ratio |
|---|---|---|---|---|---|
| IEEE 118, 0.8 | 0.198 | 15,502 (all) | 0.004 / 0.41 / 0.85 | 0 | 0.966 (series: 0.9987) |
| IEEE 118, 1.0 | 0.198 | 15,502 (all) | 0.004 / 0.42 / 0.87 | 0 | 0.963 (series: 0.9995) |
| ACTIVSg200, 0.8 | 0.149 | 14,723 (all) | 0.013 / 0.56 / 0.97 | 0 | 0.965 (series: 0.989) |
| ACTIVSg200, 1.0 | 0.149 | 14,723 (all) | 0.014 / 0.56 / 0.97 | 0 | 0.962 (series: 0.996) |
| PEGASE 1354, 1.0 | 0.092 | 1,019,734 of 1,021,162 | 0.0007 / 0.08 / 1.02* | 0 (1.1e9 checks) | 0.9998 |

\*The only pair with c ≥ 1 is 430+431 (two parallel lines 428–1177). It fails the inertia test, as Theorem B(a) requires.

The rev3 linearized model on IEEE 118, recomputed here, has a coupling ‖Γ‖ with median 0.41 and ‖Γ‖ ≥ 1 for 25.2% of pairs at λ = 0.8 and 25.3% at λ = 1.0.

### 4.2 Exactness and effort

| System, λ | Violated | \|S*\| | Strong (a priori) | Search evals | Brute evals | Reduction | Pairs ever solved | Mismatches |
|---|---|---|---|---|---|---|---|---|
| IEEE 118, 0.8 | 26 | 19 | 24.4% | 5,414 | 1.98e6 | 367 | 4,018 (26%) | 0 |
| IEEE 118, 1.0 | 34 | 25 | 25.1% | 5,920 | 1.95e6 | 330 | 4,292 (28%) | 0 |
| ACTIVSg200, 0.8 | 92 | 24 | 41.9% | 11,578 | 4.77e6 | 412 | 905 (6%) | 0 |
| ACTIVSg200, 1.0 | 119 | 25 | 42.6% | 9,213 | 4.77e6 | 518 | 703 (5%) | 0 |
| PEGASE 1354, 1.0 | 418 | 162 | 3.8% | 340,861 | 1.94e9 | 5,696 | 186,111 (18%) | 0 |

- **Mismatches** compare the worst value and the full tie set of every criterion.
- **ε.** On IEEE 118, ε = 0.05 and 0.1 also gave 0 mismatches but needed more evaluations (reductions 105–193). ε = 0.02 was best.
- **Run time on PEGASE 1354.** The search took 18.7 s, plus 4.2 s for the cosines of all pairs, against 61.6 s for brute force.
- **Rev3 for comparison** (from the study report; it solved every pair's 8×8 system first):

  | System | Violated | \|S*\| | Strong | Reduction |
  |---|---|---|---|---|
  | IEEE 118 | 22 | 15 | 30% | 353 |
  | ACTIVSg200 | 87 | 19 | 58% | 55 |
  | PEGASE 1354 | 281 | 131 | 6.5% | 3,138 |

  These counts differ from the energy model's because the two models' violated sets differ.

### 4.3 Accuracy against AC voltages (IEEE 118, all pairs with an AC solution)

| | λ = 0.8 | λ = 1.0 |
|---|---|---|
| AC-violated criteria / AC \|S*\| | 23 / 13 | 30 / 23 |
| **Energy model, charging removed:** missed / false / rank-1 / rank ≤ 5 / set covers AC worst / corr | 3 / 6 / 20 / 21 / 19 / 0.980 | 3 / 7 / 23 / 26 / 23 / 0.967 |
| **Energy model, series only** | 2 / 4 / 19 / 21 / 19 / 0.979 | 5 / 4 / 21 / 25 / 21 / 0.968 |
| **Rev3 linearized** | 1 / 0 / 20 / 22 / 22 / 0.985 | 9 / 1 / 24 / 26 / 20 / 0.975 |
| **Decoupled** | 11 / 1 / 18 / 21 / 11 / 0.836 | 15 / 2 / 19 / 23 / 14 / 0.769 |

- **Misses.** Over both loadings the energy model misses 6 of 53 AC violations, against 10 for rev3 and 26 for the decoupled model.
- **Bias.** The energy model errs on the conservative side: it raises more false flags (13 against 1).
- **The near-collapse pair, lines 45–46 + 45–49.** At λ = 0.8 the AC drop at bus 45 is 0.216 p.u. The energy model predicts 0.357, rev3 predicted 0.079 and the decoupled model 0.006. At λ = 1.0, where AC has no solution, the energy model predicts 0.61. This pair also has the largest coupling cosine in the system (0.85 and 0.87). The model now overstates the pair that the earlier models understated most.
- **Collapse detection on PEGASE 1354.** The inertia test flags one single outage (branch 75, buses 471–428, with its 1,427 pairs) and the pair 430+431. AC Newton from the base state fails to converge for both.

### 4.4 Thermal criteria in the same model (IEEE 118, against AC MVA ratings)

The bound is valid here too: 0 violations, worst ratio 0.977–0.9995.

| Metric | Energy model, λ = 0.8 | DC, λ = 0.8 | Energy model, λ = 1.0 | DC, λ = 1.0 |
|---|---|---|---|---|
| AC worst pair at rank 1 (of 67 / 136) | 59 | 60 | 98 | 109 |
| AC worst pair at rank ≤ 5 | 65 | 67 | 131 | 135 |
| Worst rank | 6 | 5 | 6 | 168 |
| Lowest AC value of the model's top pair (ranked by \|value\|), relative to the AC worst | 0.57 | 0.92 | 0.50 | 0.73 |

- **Two ways to measure it.** The ratio row ranks pairs by the absolute value. The study report took the better of the DC worst pairs for the two flow directions and got 0.79 for DC at λ = 1.0.
- **Magnitude understatement.** On the AC worst pairs the energy model understates the MVA loading by about 10% (median). It therefore misses 22–23 of the AC thermal flags.
- **Recommendation.** DC remains the better thermal model, and it has the sharper constants. The energy model's main use is voltage.

## 5. What this means for the paper

1. **Restore thermal and voltage on equal footing.** Suggested title: "Exact Minimum Bounding Sets for NERC P6 (N-1-1) Thermal and Voltage Contingency Analysis in Linear Network Models". Apply one scope sentence to both: exact for the linear model, not a bound on AC.
2. **Replace Section V (the two voltage models)** with:
   - Theorems A and B for the class;
   - DC as the special case with zero remainder (projector, sharper constant, budget);
   - the energy model as the voltage instance.

   Props. 6 and 7 become one remark explaining why the decoupled and power-mismatch forms fall outside the class. This should be about length-neutral against the 10-page limit.
3. **Rerun before claiming more.** PEGASE 2869 and ACTIVSg2000 have not been run (`esearch.py` handles them; ACTIVSg2000 needs the `.m` file path), and the AC accuracy check covers only IEEE 118.

## 6. What is still open

1. **Losses.** The energy model drops conductances, as DC does. A lossy model is non-symmetric. A plausible route is a sectorial bound: the Hermitian part is the susceptance Laplacian and the skew part comes from conductance, with an angle of at most atan(max r/x). That angle is 25° on IEEE 118, 13° on ACTIVSg200 and 55° on PEGASE 1354. This is unproven.
2. **No coupling budget.** The remainder is indefinite, so the strong set has no a priori count. It is still computed exactly before the search.
3. **Charging-removing outages.** c < 1 is guaranteed only for semidefinite stamps. It held on every positive definite pair tested.
4. **A ≻ 0 is a hypothesis to check per case.** It is equivalent to positive definiteness of the lossless polar Jacobian, and it held in all runs here.
5. **Unchanged from rev3:** no link from linear to AC values, discrete controls (Q-limits, taps, switched shunts), and the cost of per-pair AC guarantees.
