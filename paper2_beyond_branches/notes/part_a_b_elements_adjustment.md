# Closing the three gaps: non-branch elements, adjustment, and AC

*This file holds the linear parts (A, B) of the plan of Oct. 29, 2026; the AC part (C) and the shared next steps are in [`part_c_ac_formulation.md`](../../paper3_ac_screening/notes/part_c_ac_formulation.md). The text is as written; it was split by part on 2026-11-30.*

T. N. Thacker. Oct. 29, 2026. This is a working plan. Each part states the mathematics first, then the decisions that follow from it, then the simulations that test it. Results are appended in Section 4 as they come in.

The three gaps in manuscript v8:

1. **Branches only.** Definition 2 covers elements that remove a matrix term. It does not cover elements that change an injection (generators, HVDC poles, load loss) or elements that release a constraint (generator voltage control). P6 lists shunt devices and DC poles; P3 lists generators.
2. **Adjustment is weak.** (a) The study code separates by enumerating every row at every iteration. Sec. VI says Algorithm 1 does this, but no code does. (b) Theorem 6(ii) proves a value, not an adjustment. (c) The Helly bound $d$ (53 and 152) does not explain the witnesses of at most 4 and 8 that were observed. (d) There is no bounding-set definition under adjustment. (e) The study covers one system, thermal rows only.
3. **No AC formulation.** Every bound sits on top of a linearization at the base point. There is no exact AC statement that keeps the low-rank outage structure, so nothing links the linear sets to AC.

One idea serves all three. **Split the model into a network part, which is exactly linear and changes by low-rank terms under outage, and an injection part, which is bus-local.** In DC the injection part is constant. Under adjustment it is affine in the controls. In AC, written in current-injection form, it is the only place the nonlinearity lives.

---

## 1. Part A: elements that are not branches

### A.1 The generalized low-rank outage model

**Definition A1.** Element $o$ carries $(U_o,\Sigma_o,V_o,z_o,r_o)$: a branch term $U_o\Sigma_oV_o^\top$ of rank $\nu_o\ge0$ ($\Sigma_o$ nonsingular; $V_o=U_o$ in symmetric models), a vector $z_o\in\mathbb R^{\nu_o}$, and an **injection change** $r_o\in\mathbb R^n$. After outage set $O$,
$$H_{-O}\,\Delta z^O=U_O\Sigma_Oz_O+r_O,\qquad H_{-O}=H-U_O\Sigma_OV_O^\top .$$
A pure injection element has $\nu_o=0$; a branch has $r_o=0$.

**Theorem A1 (shift, then remove).** Let $x^r=H^{-1}r_O$ and $K_O=\Sigma_O^{-1}-V_O^\top H^{-1}U_O$. If $K_O$ is nonsingular,
$$\Delta z^O=x^r+H^{-1}U_OK_O^{-1}\bigl(z_O+V_O^\top x^r\bigr).$$
The collapse test of Theorem 4 is unchanged, because $r_O$ does not enter $H_{-O}$.

*Proof.* Woodbury gives $H_{-O}^{-1}=H^{-1}+H^{-1}UK^{-1}V^\top H^{-1}$. Applied to $U\Sigma z$ it gives $H^{-1}UK^{-1}z$ (Theorem 4(ii)). Applied to $r$ it gives $x^r+H^{-1}UK^{-1}V^\top x^r$. ∎

The physical reading: apply the injection change first, then remove the branch terms from the shifted state. In DC this says $f^{O}=$ (the LODF pair formula applied to the post-injection flows $f+\mathrm{PTDF}\,r_O$).

**Normalized form.** Let $\bar s_o=D_o(z_o+V_o^\top H^{-1}r_o)$ be the self-shifted stress and $\rho_{o|p}=D_oV_o^\top H^{-1}r_p$ the cross shift. With $r$ additive,
$$\ell^\top\Delta z^{kj}=\ell^\top H^{-1}(r_k+r_j)+\gamma^\top C^{-1}(\bar s+\rho^\times),\qquad \rho^\times=(\rho_{k|j},\rho_{j|k}),$$
and the interaction is $\Delta^\times=\gamma^\top(C^{-1}-\Omega)\bar s+\gamma^\top C^{-1}\rho^\times$.

**Theorem A2 (interaction).** If $c=c_{kj}<1$, then $|\Delta^\times|\le\|\gamma\|\bigl(c\|\bar s\|+\|\rho^\times\|\bigr)/(1-c)$. In DC, by the Gram structure, $|\Delta^\times_m|\le\xi_m\bigl(|c|\|\bar s\|+\|\rho^\times\|\bigr)/\sqrt{1-|c|}$.

*Proof.* The first term is Theorem 5. For the second, $\|C^{-1}\|\le1/(1-c)$. In DC, $\|UC^{-1}\rho\|^2=\rho^\top C^{-1}\rho\le\|\rho\|^2/(1-|c|)$. ∎

When one element is a pure injection ($\nu_g=0$), $C$ is the other element's block alone, and the interaction is exactly $\gamma_b^\top\Omega_b\rho_{b|g}$. In DC that is $-\xi_m c_{mb}\rho_{b|g}$.

### A.2 The cut-space cosine and its budget (DC)

Let $y_g=W^{1/2}AL^+r_g=\Delta f^g/\sqrt b$ (elementwise). It lies in $\mathrm{range}\,\Pi$, and $E_g=\|y_g\|=(r_g^\top L^+r_g)^{1/2}$ is the injection energy. Define the **cut-space cosine**
$$\tau_{gb}=\frac{\langle\Pi e_b,y_g\rangle}{\|\Pi e_b\|\,\|y_g\|}=\frac{\Delta f^g_b/\sqrt{b_b}}{\sqrt{\Pi_{bb}}\,E_g},\qquad \rho_{b|g}=\frac{\Delta f^g_b}{\sqrt{b_bQ_{bb}}}=\tau_{gb}E_g\sqrt{\Pi_{bb}/Q_{bb}} .$$

**Theorem A3 (cut-space budget).** For every injection element with $r_g\ne0$, $\sum_b\Pi_{bb}\tau_{gb}^2=1$. Hence $|\{b:|\tau_{gb}|>\varepsilon,\ \Pi_{bb}\ge\delta\}|<1/(\varepsilon^2\delta)$, a count that does not depend on the size of the network.

*Proof.* $\sum_by_{g,b}^2=\|y_g\|^2$. ∎

This is the dual of Theorem 2: branch–branch coupling lives in the cycle space ($Q$), injection–branch coupling in the cut space ($\Pi=I-Q$).

**Weak scores for injection–branch pairs.** For $|\tau_{gb}|\le\varepsilon$, $|\Delta^\times_m|\le\varepsilon\xi_mE_g\beta_{mb}$ with $\beta_{mb}=|c_{mb}|\sqrt{\Pi_{bb}/Q_{bb}}$. By AM–GM, for every $t>0$,
$$w_g=\sigma\Delta^g_m+\tfrac{\varepsilon\xi_m}{2t}E_g^2,\qquad w_b=\sigma\Delta^b_m+\tfrac{\varepsilon\xi_mt}{2}\beta_{mb}^2 ,$$
with $t=\max_b\beta_{mb}/\max_gE_g$. Strong injection–branch pairs are evaluated directly. Their exact value costs $O(1)$ from the single-outage data, $f^{gb}_m=f_m+\Delta f^g_m+d_{mb}(f_b+\Delta f^g_b)$.

### A.3 Generator pairs with participation pickup (DC)

With participation $\alpha$ (renormalized over the units that remain), $r_g=P_g(\alpha^{(g)}-e_g)$ and $\alpha^{(O)}=(\alpha-\sum_{g\in O}\beta_g\hat e_g)/(1-\sum_{O}\beta_g)$.

**Theorem A4.** $\Delta^\times_{g_1g_2}=\mathrm{PTDF}\,[P_1\beta_2(\alpha^{(1)}-\hat e_2)+P_2\beta_1(\alpha^{(2)}-\hat e_1)]/(1-\beta_1-\beta_2)$, which is first order in the participation factors.

*Proof.* $\alpha^{(12)}-\alpha^{(1)}=\beta_2(\alpha^{(1)}-\hat e_2)/(1-\beta_1-\beta_2)$. The $\hat e$ terms cancel in $r_{12}-r_1-r_2$. ∎

Because $|\mathrm{PTDF}_m(\alpha^{(O)}-\hat e_g)|\le2M_m$, with $M_m$ the largest PTDF magnitude of a generator bus on $m$, generator pairs get a uniform per-criterion interaction cap $2M_m(P_1\beta_2+P_2\beta_1)/(1-2\beta_{\max})$, which is separable by AM–GM.

### A.4 Element catalog

| Element | DC | Energy model / AC |
|---|---|---|
| Circuit, transformer, PST | $U=a$, $\Sigma=b$, $z=a^\top\theta-\varphi$, $r=0$ | rank ≤ 4 terminal term, $r=0$ |
| Multi-branch (common tower, breaker failure, 3-winding) | $U=[a_\ell]_{\ell\in K}$ | stacked terms |
| Shunt (capacitor, reactor) | none (no DC flow effect) | bus-local $U=[e_i,e_{n+i}]$, $\Sigma=-b_{sh}I_2$, $z=x_{b,i}$ |
| Series compensation bypass | $\Sigma<0$ (indefinite); $c<1$ checked | same |
| Generator (P3) | $r_g=P_g(\alpha^{(g)}-e_g)$ | injection change plus release of the voltage constraint (A.5) |
| HVDC pole | $r=P_{pole}(e_{inv}-e_{rect})$ | $P$ and $Q$ injection change; filter banks as shunt terms |
| Load loss or interruption | $r$ | $r$ |

### A.5 Elements that release a constraint

Loss of a generator's voltage control adds a free coordinate (the radial direction at bus $i$). It does not subtract a term. The new matrix is the bordered $H^+=[H\ h;\ h^\top\ \eta]$, and Haynsworth gives $H^+\succ0\iff\kappa=\eta-h^\top H^{-1}h>0$. Equivalently, model voltage control as a bus-local radial stiffness $k\,u_iu_i^\top$ (droop). For finite $k$ this is an ordinary semi-definite element, and the constrained model is the limit $k\to\infty$. Every theorem then holds for finite $k$, and the limits are continuous. The AC formulation of Part C treats this exactly, as a bus-local change.

**Decisions.** (1) Implement Definition A1 as a dense reference class and validate Theorems A1 and A2 on mixed element sets, energy-model shunts included. (2) Implement a vectorized DC mixed search over branches and generators with three streams (branch–branch, generator–branch, generator–generator) merged by bound. (3) Verify Theorem A3 to rounding.

**Tests.** (T-A1) Pair formula against a direct solve, for every element type. (T-A2) Interaction bound over all triples on IEEE 118, branches plus 54 generators. (T-A3) Budget identity. (T-A4) Mixed search against brute force: worst value and tie set of every criterion.

---

## 2. Part B: adjustment between contingencies

### B.1 What the problem is

After first contingency $k$, controls $u\in U_k$ (a box with power balance). DC flows are path independent: the final state depends on the network and the injections, not on the order. With the control PTDF $H_B$,
$$f^{k,u,j}=F_{-kj}(P+Bu)=\text{(pair formula applied to the base flows }f+H_Bu).$$
In the language of Part A, an adjustment is an injection change $r(u)=Bu$, and Theorem A1 applies verbatim. That includes voltage rows in the energy model and the AC formulation of Part C.

Two forms. The cost form is (13). The **minimax form** is $\varphi_k^*=\min_{u\in U_k}\max_{(j,\chi)}\sigma f^{k,u,j}_m/R_m$. It is the adjustment-aware analog of a criterion's worst value, and $k$ passes exactly when $\varphi_k^*\le1$.

**Correction to Theorem 6(ii).** A set of rows that reproduces the optimal *value* does not reproduce an optimal *adjustment*. When the reduced program has several optima, one of them may violate an omitted row. The correct statement pairs a **witness** (rows that fix the value) with a **verification** (a proof, by the bounds, that the chosen $u^*$ satisfies every other row). The planner's output for $k$ is $(\text{status},u_k^*,W_k,\text{enclosure})$. The adjusted bounding set is $\bigcup_k\{k\}\times W_k$.

### B.2 A sharper witness bound

**Theorem B1 (basis bound).** Let $u^*$ be an optimal basic solution, $F$ the controls strictly inside their bounds at $u^*$, and $e$ the number of independent equalities ($e=1$ for balance). Then some witness has at most $|F|-e$ rows. For an infeasible $k$, applied to the phase-1 program $\min t$ s.t. rows $\le R+t$, some infeasibility witness has at most $|F|-e+1$ rows.

*Proof.* A vertex is fixed by $n_u$ linearly independent active constraints: the $e$ equalities, the $n_u-|F|$ active bounds, and therefore $|F|-e$ rows. An optimal basis carries a dual solution supported on it. With only those rows the same basis is primal and dual feasible, so the value is the same. ∎

$|F|\le d+1$ always, so Theorem B1 contains Theorem 6. Under ramp limits most controls sit at a bound or at zero (in the split $u=u^+-u^-$ form), so $|F|$ is small. This is the predicted explanation for witnesses of at most 4.

**Corrections found by simulation (Sec. 4).** (a) $e$ must be the rank of the equalities restricted to the free controls, $e_{\rm eff}$. When $|F|=0$ the balance row is implied by the active bounds and $e_{\rm eff}=0$. (b) At a degenerate vertex some basic variables sit at a bound, so $|F|$ undercounts the basis. With degeneracy degree $\delta=(\text{active constraints})-n$, the bound is $|F|-e_{\rm eff}+\delta$ (feasible) and $|F|-e_{\rm eff}+\delta+1$ (phase 1).

### B.3 Exact separation with bounds, and robust immunity

For fixed $k$, the post-$k$ network is a DC network with projector $Q^{(k)}=Q-q_kq_k^\top/Q_{kk}$. Each second contingency is a **single** outage in it:
$$f^{k,u,j}_m=f^{k,u}_m+d^{(k)}_{mj}f^{k,u}_j=f^{k,u}_m-\xi^{(k)}_mc^{(k)}_{mj}S^{(k)}_j(u).$$
**Proposition B2 (N-1 immunity in the post-$k$ network).** At a given $u$, criterion $m$ cannot be violated by any $j$ if $|f^{k,u}_m|+\xi^{(k)}_m\max_j|S^{(k)}_j(u)|\le R_m$. For non-immune $m$, scan $j$ in decreasing $|S^{(k)}_j(u)|$ and stop once $\sigma f^{k,u}_m+\xi^{(k)}_m|S^{(k)}_j|\le\max(R_m,\text{best})$.

*Proof.* $|c^{(k)}_{mj}|\le1$ (cosine). The scan is Algorithm 1 for one index. ∎

The cost per iteration drops from $|E||M|$ row evaluations to $O(|E|\log|E|+|M|)$ plus the scanned rows.

**Proposition B3 (robust immunity over a level set).** Let $\bar c_k$ be the cost of any adjustment known to be feasible, and $\mathcal U_k=\{u\in U_k:\gamma^\top u\le\bar c_k\}$, which contains every optimum. A row whose supremum over $\mathcal U_k$ is at most $R_m$ can be removed without changing the optimal value, the optimal set, or the witnesses. For the cost $\|u\|_1$ with balance,
$$\sup_{u\in\mathcal U_k}a^\top u\le\min\Bigl(h_{\mathrm{box}}(a),\ \tfrac{\bar c_k}{2}(\max_ia_i-\min_ia_i)\Bigr).$$
*Proof.* The optimal set lies in $\mathcal U_k$. With $\sum u=0$ and $\|u\|_1\le\bar c$, the positive and negative parts each sum to at most $\bar c/2$. ∎

**Decisions.** (1) A new module `p6bound/linear/adjust.py`: per first contingency, constraint generation whose separation is Proposition B2, with Proposition B3 used to pre-screen rows once a feasible cost is known. (2) Reproduce `paper1_linear_bounding_sets/results/redispatch_*.json` exactly (status of every $k$, LP value, witnesses), and count row evaluations against the enumeration. (3) Record $|F|$ and check Theorem B1 on every $k$. (4) Run IEEE 118 and ACTIVSg200 at three loadings, with and without load interruption. (5) Voltage rows follow from Part A ($r(u)=Bu$ in the energy model). They are planned, not part of this pass.

**Tests.** (T-B1) Same status and value as the enumeration for every $k$. (T-B2) Witness size $\le|F|-e$ (feasible) and $\le|F|-e+1$ (infeasible). (T-B3) Evaluation counts.

---

## 4. Results (Oct. 29, 2026)

Scripts: `scripts/`. Results: `data/`. Code: `p6bound.linear.elements`, `p6bound.linear.adjust`, `p6bound.nonlinear.cim`. Tests: `paper3_ac_screening/tests/test_extensions_nonlinear.py`. The suite passes, 28 tests.

### 4.1 Part A: elements that are not branches

**Theory checks, IEEE 118, 177 branches plus 54 generators.**

| Check | Result |
|---|---|
| Theorem A1, generator–branch pair formula against a direct solve | max error 7e-14 |
| Theorem A4, generator-pair interaction formula | 1e-11 |
| Theorem A3, $\sum_b\Pi_{bb}\tau_{gb}^2=1$ | 4e-16 |
| Interaction identity $\lvert\Delta^\times\rvert=\xi_m\lvert c_{mb}\rvert\lvert\tau_{gb}\rvert E_g\sqrt{\Pi_{bb}/Q_{bb}}$ | 3e-16 relative |
| Energy model with the 8 PQ-bus shunts and an HVDC-pole injection, mixed with branches: Theorem A1 | 8e-11 |
| Same: Theorem A2 bound | 0 violations, worst ratio 0.94 |

**Mixed search against brute force over all branch–branch, generator–branch and generator–generator pairs.** There were 0 mismatches in worst value and full tie set, for every criterion, at $\varepsilon=0.02$ and $0.05$.

| System, λ | Violated criteria | $\lvert S^*\rvert$ | Worst pair BB / GB / GG | Brute-force evals | Search evals | Reduction |
|---|---|---|---|---|---|---|
| IEEE 118, 0.8 | 126 | 59 | 66 / 43 / 20 | 4.93e6 | 15,380 | 320 |
| IEEE 118, 1.0 | 211 | 103 | 127 / 72 / 23 | 4.93e6 | 21,378 | 230 |
| ACTIVSg200, 0.8 | 126 | 52 | 150 / 8 / 1 | 5.39e6 | 27,906 | 193 |
| ACTIVSg200, 1.0 | 212 | 76 | 231 / 14 / 28 | 5.39e6 | 34,561 | 156 |

(The BB/GB/GG columns count tied maximizers, so they can exceed the number of criteria.)

- **A branch-only study misses most of these worst cases.** On IEEE 118 at λ = 1.0 the violated criteria rise from 155 to 211 once generators are included, and pairs involving a generator make up 95 of the 222 tied maximizers.
- **The branch–branch part is unchanged.** It takes exactly the 20,100 evaluations of Table I.
- **Decisions made along the way.**
  - Participation is pro rata on base output. With participation by pmax, the placeholder rating of the IEEE 118 slack unit gives it α ≈ 1, and the Theorem A4 denominator vanishes.
  - The GB score uses $\xi_m\beta_{mb}=\lvert d_{mb}\rvert\sqrt{b_b\Pi_{bb}}$, which is finite on near-bridges.
  - The AM–GM split uses $t=E_{\max}/\gamma_{\max}$. The inverse choice is valid but costs about 3×.
- **Not yet run:** PEGASE 1354. The brute-force comparison needs about 11 GB as written and was stopped.

### 4.2 Part B: adjustment

**Exact reproduction.** The bound-based code reproduces `paper1_linear_bounding_sets/results/redispatch_*.json` exactly at all six settings (λ = 0.8, 0.9, 1.0, with and without load interruption). For all 177 first contingencies the status, witness counts and redispatch agree to 1e-11.

**Row evaluations.** "Pair mode" lists every row violated at $u=0$ with Algorithm 1 over unordered pairs. That proves every first contingency that passes without adjustment and supplies the first row of the others. Later iterations use Proposition B2.

| System | λ = 0.8 | 0.8 + shed | 0.9 | 0.9 + shed | 1.0 | 1.0 + shed |
|---|---|---|---|---|---|---|
| IEEE 118, evaluation reduction against enumeration | 19× | 15× | 12× | 9× | 8× | 6× |
| ACTIVSg200 | 47× | 13× | 25× | 10× | 23× | 7× |

Proposition B2's bound $\lvert d^{(k)}_{mj}\rvert\le\xi^{(k)}_m/\sqrt{b_jQ^{(k)}_{jj}}$ held, with worst ratio exactly 1.0. Wall-clock time is still 2–3× *slower* than the vectorized enumeration on these small systems, because the scan is an interpreted loop.

**Theorem B1 explains the small witnesses.** The witness equals $|F|-1$ for 93–100% of secured first contingencies on both systems. So witnesses are small because few controls are strictly inside their limits at the optimum, not because $d$ is small. Simulation found two corrections to the first statement, both now in B.2:
- $e_{\rm eff}=0$ when $|F|=0$ (IEEE 118, phase 1);
- a degeneracy term $\delta$ (ACTIVSg200, $k=126$: 185 active constraints at an $n=184$ vertex, witness 5 against $|F|-1=4$).

With both corrections the bound held in every case.

