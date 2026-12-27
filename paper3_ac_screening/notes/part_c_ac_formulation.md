# Closing the three gaps: non-branch elements, adjustment, and AC

*This file holds the AC part (C) of the plan of Oct. 29, 2026, its results and the next steps for all three parts; Parts A and B are in [`part_a_b_elements_adjustment.md`](../../paper2_beyond_branches/notes/part_a_b_elements_adjustment.md). The text is as written; it was split by part on 2026-11-30.*

T. N. Thacker. Oct. 29, 2026. This is a working plan. Each part states the mathematics first, then the decisions that follow from it, then the simulations that test it. Results are appended in Section 4 as they come in.

The three gaps in manuscript v8:

1. **Branches only.** Definition 2 covers elements that remove a matrix term. It does not cover elements that change an injection (generators, HVDC poles, load loss) or elements that release a constraint (generator voltage control). P6 lists shunt devices and DC poles; P3 lists generators.
2. **Adjustment is weak.** (a) The study code separates by enumerating every row at every iteration. Sec. VI says Algorithm 1 does this, but no code does. (b) Theorem 6(ii) proves a value, not an adjustment. (c) The Helly bound $d$ (53 and 152) does not explain the witnesses of at most 4 and 8 that were observed. (d) There is no bounding-set definition under adjustment. (e) The study covers one system, thermal rows only.
3. **No AC formulation.** Every bound sits on top of a linearization at the base point. There is no exact AC statement that keeps the low-rank outage structure, so nothing links the linear sets to AC.

One idea serves all three. **Split the model into a network part, which is exactly linear and changes by low-rank terms under outage, and an injection part, which is bus-local.** In DC the injection part is constant. Under adjustment it is affine in the controls. In AC, written in current-injection form, it is the only place the nonlinearity lives.

---

## 3. Part C: a formulation for the AC equations

### C.1 Exact structure in current-injection form

Unknowns: the complex bus voltages $V_i$ (non-slack), and $Q_i$ at PV buses. Equations:
- **network:** $I=YV$, with $Y$ the full lossy admittance (charging, shunts, taps, phase shifters). This part is **linear**.
- **bus-local:** PQ, $I_i=\overline{S_i/V_i}$ (or a ZIP law); PV, $I_i=\overline{(P_i+\mathrm jQ_i)/V_i}$ and $|V_i|^2=V_i^{\rm set\,2}$.

A branch or shunt outage subtracts an exact low-rank term from $Y$: rank ≤ 2 complex, so ≤ 4 real. A generator outage, a load loss, a Q-limit switch or an HVDC pole loss changes only bus-local equations. **So every P6 and P3 element is either a low-rank network term or a bus-local change, with no approximation.** In real form, $\Phi_p(x)=\mathbf Y_px-g_p(x)=0$.

### C.2 The linear model and its bound, without symmetry

A Newton step from $x_b$ gives $\mathcal A_p\delta=U_p\Sigma_pz_p$ with $\mathcal A_p=\mathcal A-U_p\Sigma_pV_p^\top$ and $\mathcal A=\mathbf Y-g'(x_b)$. This is the **current-injection model** (CIM). Without losses, and with the PV treatment of Sec. V-B, it is the energy model up to a fixed rotation. With losses, $\mathcal A$ is not symmetric.

**Theorem C1 (low-rank outage models without symmetry).** Let $K_{oo}=X_o\Lambda_oY_o^\top$ (SVD), and define the two-sided normalization $D^L_o=X_o\Lambda_o^{-1/2}X_o^\top$, $D^R_o=Y_o\Lambda_o^{-1/2}Y_o^\top$, so that $D^L_oK_{oo}D^R_o=\Omega_o=X_oY_o^\top$ is orthogonal. Let $s_o=D^L_oz_o$, $\gamma_o=D^R_oU_o^\top\mathcal A^{-\top}\ell$, $G_{kj}=-D^L_kV_k^\top\mathcal A^{-1}U_jD^R_j$, and $c_{kj}=\max(\|G_{kj}\|,\|G_{jk}\|)$. Then (i) $\det\mathcal A_{-O}=\det\mathcal A\,\det\Sigma_O\det K_O$; (ii) $\ell^\top\Delta z^{kj}=\gamma^\top C^{-1}s$; and (iii) if $c<1$, the two bounds (11) hold with the same constants $c/(1-c)$ and $1/(1-c)$.

*Proof.* (i) is the matrix determinant lemma. For (iii), $C=\Omega(I+\Omega^\top\tilde G)$ with $\Omega$ orthogonal and $\|\Omega^\top\tilde G\|=c$. The proof of Theorem 5(ii) then goes through as written. For symmetric $K$ the SVD normalization is the paper's $D_o,\Omega_o$. ∎

Symmetry supplies three things only: a guarantee that $c<1$ (semi-definite terms), the exact inertia collapse test, and the DC Gram constant. **The a priori search itself does not need symmetry.** The paper's finding that the coupling of the power-mismatch model exceeds one on 25% of pairs used a one-sided normalization. **Prediction:** with the two-sided normalization, $c<1$ for almost all pairs in both the CIM and the power-mismatch model.

### C.3 The AC remainder: a componentwise enclosure

Let $\delta=x^{AC}_p-x_b$. Then $\mathcal A_p\delta=U_p\Sigma_pz_p+R(\delta)$, where $R(\delta)=g(x_b+\delta)-g(x_b)-g'(x_b)\delta$ is **bus-local**. On $\|\delta_i\|\le\rho_i$, $\|R_i\|\le\frac12L_i\|\delta_i\|^2$ and $R_i$ is $L_i\rho_i$-Lipschitz. For a PQ bus, $L_i=2|S_i|/(|V_{b,i}|-\rho_i)^3$. PV buses get groups $(V_i,Q_i)$ with the corresponding second derivatives. Let $\delta^L=\mathcal A_p^{-1}U_p\Sigma_pz_p$ and let $G_p$ be the matrix of block norms of $\mathcal A_p^{-1}$.

**Theorem C2 (componentwise Kantorovich).** If $\rho>0$ satisfies $a+\frac12G_p\,\mathrm{diag}(L)\,\rho^{\circ2}\le\rho$, with $a_i=\|\delta^L_i\|$, and the spectral radius of $G_p\,\mathrm{diag}(L\circ\rho)$ is below 1, then the AC pair equations have exactly one solution with $\|\delta_i\|\le\rho_i$ for all $i$. For every linear functional, $|\ell^\top(\delta-\delta^L)|\le\frac12\sum_i\|(\ell^\top\mathcal A_p^{-1})_i\|L_i\rho_i^2$. For voltage magnitudes, add $\rho_i^2/(2(|V_{b,i}|-\rho_i))$ for the curvature of $|\cdot|$.

*Proof.* $T(\delta)=\delta^L+\mathcal A_p^{-1}R(\delta)$ maps the box into itself, by the first inequality taken block by block. It is a componentwise contraction with nonnegative matrix $M=G_p\mathrm{diag}(L\rho)$. Because $r(M)<1$, $w=(I-M)^{-1}\mathbf 1>0$ satisfies $Mw<w$, so $T$ is a contraction in the weighted max-norm $\max_i\|\delta_i\|/w_i$. Banach's fixed-point theorem gives existence and uniqueness. ∎

Unlike (14), this needs no AC iterate and no Jacobian at the solution. It needs only the linear-model pair solve. The network part is linear, so the Lipschitz constants are **bus-local** (a few p.u.), not the network-wide 3,095 that made the classical bound vacuous.

**Theorem C2′ (chord test).** Let $x^{(m+1)}=x^{(m)}-\mathcal A_p^{-1}\Phi_p(x^{(m)})$, which needs Woodbury solves only, and let $s$ be the groupwise size of the next step. The chord map $T(x)=x-\mathcal A_p^{-1}\Phi_p(x)$ has $T'(y)=\mathcal A_p^{-1}(g'(y)-g'(x_b))$, so on the box $|x-x^{(m)}|\le\rho$ it has componentwise Lipschitz matrix $G_pN(t)$ with $t=|x^{(m)}-x_b|+\rho$. Suppose $\rho\ge s+G_pN(t)\rho$ and the spectral radius of $G_pN(t)$ is below 1. Then $T$ maps the box into itself and contracts in a weighted max-norm, so the AC solution exists in the box and is unique there. In practice $\rho=\rho^*+\eta w$ with $w$ a Perron-type vector, which makes the self-map strict.

*Proof.* $|T(x)-x^{(m)}|\le|T(x)-T(x^{(m)})|+|T(x^{(m)})-x^{(m)}|\le G_pN\rho+s\le\rho$. Contraction follows as in Theorem C2. ∎

### C.4 From enclosure to exclusion (the a priori layer)

By Woodbury, $\mathcal A_p^{-1}=\mathcal A^{-1}+(\mathcal A^{-1}U D^R)\,C^{-1}(D^LV^\top\mathcal A^{-1})$. So $G_p\le G_0+(\zeta_k+\zeta_j)(\eta_k+\eta_j)^\top/(1-c)$ entrywise, with per-element bus exposure vectors $\zeta_o,\eta_o$. Also $a\le a^k+a^j+c(\zeta_k+\zeta_j)\|s\|/(1-c)$. Every ingredient of Theorem C2 is then bounded by single-outage quantities and $c$. By monotonicity of the minimal solution of the majorant inequality, and $(x+y)^2\le2x^2+2y^2$, the remainder bound of a weak pair splits into per-element scores. Pairs for which the a priori majorant has no solution become a third stream of "AC-strong" pairs, found by a sorted-sum heap. **Algorithm 1 then excludes AC pairs**: popped pairs get a per-pair enclosure (Theorem C2, or (14)), and the rest are excluded by proven bounds. This closes gaps 1 and 2 of Sec. VII whenever the majorants exist.

**Decisions.** (1) Build the exact current-injection formulation and its CIM on IEEE 118, and validate it against the stored AC solutions of all pairs (`paper1_linear_bounding_sets/results/ac_loads_*.npz`). (2) Measure the two-sided coupling for the CIM and for the power-mismatch model. (3) Implement Theorem C2 per pair. Measure the share of pairs enclosed, check containment against AC, and compare the radius with (14). (4) Only if (3) is tight enough, build the a priori layer and an AC-exact search.

**Tests.** (T-C1) CIM against AC. (T-C2) Distribution of $c$ and the bound check. (T-C3) Enclosed share and enclosure ratio. Containment must be 100%, since it is a theorem. (T-C4) a priori layer.

### C.5 Moving the reference point (added Oct. 30)

Theorem C2′ never uses that the chord matrix is the Jacobian at $x_b$. For **any** reference point $x_r$, take the chord matrix $\mathcal A_r=\mathbf Y_p-g'(x_r)$. Then $T'(y)=\mathcal A_r^{-1}(g'(y)-g'(x_r))$, and the enclosure holds with $G_p$ replaced by the block norms of $\mathcal A_r^{-1}$ and with $t$ measured from $x_r$. Two choices keep the low-rank structure.

**Theorem C2″ (bus-local refresh).** Let $x_r$ equal $x_b$ except on a bus set $B$, where it equals the current iterate. $g'$ is bus-local, so $\mathcal A_r=\mathcal A_p+(\mathcal J(x_r)-\mathcal J(x_b))$ differs from $\mathcal A_p$ only on the rows and columns of $B$: a rank $\le3|B|$ update, applied by Woodbury on $\mathcal A_p^{-1}$. Choose $B$ greedily as the buses with the largest column contributions $(G_p^\top\mathbf 1)\circ N(t)$ to the Lipschitz matrix, doubling $|B|$ (8, 16, 32, 64) on pairs still not enclosed.

**Post-$k$ reference.** Take $x_r=x_k$, the AC solution after outage $k$ alone. The chord matrix is then $\mathcal A_k-U_j\Sigma_jV_j^\top$: one factorization per element and a rank-4 term per partner. Admittance stamps are additive, so $U_j,\Sigma_j,V_j$ do not depend on the base. For N-1-1 this is the natural base: the system after the first contingency.

Both are a posteriori: the iterate is a heuristic, the enclosure is the theorem. The last tier, $x_r$ equal to the Newton iterate itself, is a Krawczyk-type enclosure with one factorization per pair.

### C.6 Edge coordinates: why the rectangular a priori layer fails, and the polar fix

**Negative result.** For C.4 in the rectangular CIM about $x_b$, the uniform version needs $4\beta\sigma<1$ with $\beta=\max_i(G_0\Lambda)_i$ and $\sigma=\max_i a_i$. On IEEE 118, $\beta_0=189$ while single-outage deviations have median $\sigma=0.17$ p.u. (p99 20), so admissible deviations are about $10^{-3}$. The cause is structural. A distant outage rotates whole areas relative to the slack, so every rectangular coordinate in the area moves by about $|V|\varphi$, and constant-power load currents rotate with it. A tangent step $\mathrm j\varphi V$ leaves a true bus-local remainder of about $|I|\varphi^2$, while the deviations that matter (branch angle differences and magnitudes) stay small. The same effect makes the classical max-norm bound of the paper vacuous ($\ell=3{,}095$).

**Polar edge form.** For branch $b$ with stamp $[[a,b],[c,d]]$:
$$S_f=v_f^2\bar a+v_fv_t\,\bar b\,e^{\mathrm j\vartheta},\qquad S_t=v_t^2\bar d+v_tv_f\,\bar c\,e^{-\mathrm j\vartheta},\qquad \vartheta=\theta_f-\theta_t .$$
So $f(x)=\sum_bC_bh_b(E_bx)+\mathrm{shunts}(v)-S$, and the remainder depends on $\delta$ only through the **edge coordinates** $y=E\delta=(\Delta\vartheta_b,\Delta v_i)$. A rigid rotation of an area has $\Delta\vartheta=0$ inside it and costs nothing. Write $\vartheta-\arg b=\phi$. Over a box, the interval Hessian of $h_b$ has the $\vartheta\vartheta$ entry $\bar v_f\bar v_t|b|\max|\cos\phi|$ for P and $\bar v_f\bar v_t|b|\max|\sin\phi|$ for Q. The P curvature is about $|f_b|$, the Q curvature about $|b|$ (the reactive loss $I^2X$ of the redistributed flow).

**Theorem C3 (edge-space enclosure).** Let $J_p=J-\sum_{o\in O}C_oh_o'E_o$ (rank ≤ 3 per branch) and $q_p=\sum_oC_oh_o(E_ox_b)$. The pair solution satisfies $y=y^L+EJ_p^{-1}R(y)$ with $R=-\sum_{b\notin O}C_br_b-r_{\rm sh}$. If $\rho\ge|EJ_p^{-1}|\,\bar R(|y^L|+\rho)$ and the spectral radius of $|EJ_p^{-1}|N(t)$ is below 1, the AC solution exists and is unique in the box. Here $\bar R$ and $N$ are the Taylor and gradient bounds from the interval Hessians. Voltage magnitudes are coordinates, so $|v^{AC}_m-v_m-\Delta v^L_m|\le\rho_{v_m}$ with no curvature term.

*Proof.* Banach in a weighted max-norm on the range of $E$, which is invariant ($T(y)=E(\delta^L+J_p^{-1}R)$), exactly as in Theorem C2. ∎

### C.7 The a priori layer in edge coordinates (Theorem C4)

**Lemma (super-solution).** Let $\hat R$ be a quadratic majorant with nonnegative coefficients, and $f(t)=a+G\hat R(t)$. If $f(t)<t$ strictly for some $t>0$, then the minimal fixed point $t_*\le t$ exists, the spectral radius of $GN(t_*)$ is below 1, and $|y-y^L|\le t_*-a\le G\hat R(t)$.

*Proof.* Picard iteration from 0 increases and is bounded by $t$. $f'$ is monotone, so with $v=t-t_*>0$, $GN(t_*)v\le f(t)-f(t_*)<v$, and Collatz–Wielandt gives the spectral radius. ∎

So an a priori test needs only **some** strict super-solution, assembled from upper bounds.

**Convex majorant.** Fix a cap box. Replace each branch's interval Hessian $\bar H$ by $\hat H=\bar H+\mathrm{diag}(\text{off-diagonal row sums})$. It is diagonally dominant, hence PSD, and $\hat H\ge\bar H$ entrywise, so $\hat R$ is a convex quadratic, and for $\sum\alpha_i=1$:
$$\hat R\Big(\sum u_i\Big)\le\sum\hat R(u_i)/\alpha_i .$$

**Woodbury bounds.** With the two-sided normalization of Theorem C1, let $\zeta_{o,e}=\|(EJ^{-1}U_oD^R_o)_e\|$, $\eta_{o,i}=\|(D^L_oV_o^\top J^{-1})_{:,i}\|$ and $c=c_{kj}$. Then
$$J_p^{-1}=J_k^{-1}+(J_j^{-1}-J^{-1})+XD^R(C^{-1}-\Omega^{-1})D^LW,\qquad\|C^{-1}-\Omega^{-1}\|\le\tfrac c{1-c},$$
so $G_p\le G_k+\zeta_j\eta_j^\top+(\zeta_k+\zeta_j)(\eta_k+\eta_j)^\top\frac c{1-c}$, and also $\le G_0+\zeta_k\eta_k^\top+\zeta_j\eta_j^\top+(\cdots)$. The linear interaction is exact: $J_p(\delta^L-\delta^k-\delta^j)=U_j\Sigma_jV_j^\top\delta^k+U_k\Sigma_kV_k^\top\delta^j$, and $J_p^{-1}U_O\Sigma_O=XM^{-1}$, so
$$|y^L-y^k-y^j|\le\mathrm{hypot}(\zeta_k,\zeta_j)\,\bar\pi/(1-c),\qquad\bar\pi=\mathrm{hypot}(\|D^L_kV_k^\top\delta^j\|,\|D^L_jV_j^\top\delta^k\|).$$
This holds even when $q_o\notin\mathrm{range}(U_o)$, as happens at PV terminals.

**Theorem C4.** For each element and split weight $\alpha$, let $\tilde t^o_\alpha$ be the minimal solution of $t=a^o+G_o\hat R_o(t)/\alpha$, with $\tilde\rho^o=\tilde t^o-a^o$. For a pair with $\alpha_k+\alpha_j+\alpha_e=1$, let
$$\kappa=\frac{\chi_{jk}+(\chi_{kk}+\chi_{jk})\frac c{1-c}}{\alpha_k}+\frac{\chi_{kj}+(\chi_{jj}+\chi_{kj})\frac c{1-c}}{\alpha_j},\quad\chi_{lo}=\eta_l\cdot\hat R_o(\tilde t^o),$$
$$\beta=\frac2{\alpha_e}\Big(\mu_k+\mu_j+\sum_{l,o\in\{k,j\}}\eta_l\cdot\hat R(\zeta_o)\big(1+\tfrac c{1-c}\big)\Big),\quad G_0\hat R(\zeta_o)\le\mu_o\zeta_o .$$
If $\theta>\kappa+\beta(\bar\pi/(1-c)+\theta)^2$ has a solution, and $t=\tilde t^k+\tilde t^j+(\bar\pi/(1-c)+\theta)(\zeta_k+\zeta_j)$ lies in the cap box, then the AC pair solution exists and is unique in the box, and
$$|v^{AC}_m-v_m-\Delta v^L_m|\le\tilde\rho^k_m+\tilde\rho^j_m+\theta(\zeta_{k,m}+\zeta_{j,m}).$$

*Proof.* Every correction ($G_p-G_k$ acting on $\hat R(\tilde t^k)$, the linear interaction, and the remainder of the interaction group) is bounded by a scalar times $\zeta_k+\zeta_j$. So the vector super-solution inequality reduces to the scalar one, and the lemma applies. ∎

**What it costs (C4).** Per element, one dense single inverse (as for the paper's $\gamma_o$). Per pair, $O(1)$ work on scalars from the matrices $\chi$, $\eta\cdot\hat R(\zeta)$ and $\pi$, which are products over all elements, the same cost class as the couplings. The pair matrix $|EJ_p^{-1}|$ is never formed. The bound splits per element, except for the factor $\theta$, which can be capped. So it fits the weak heap of Algorithm 1 directly.

**Correction (Oct. 30, second session).** The Lemma needs a *strict* super-solution. Picard iterates approach the minimal fixed point from below, so a converged iterate is not one. The implementation now inflates the iterate along a Perron-type vector of the derivative $w\mapsto G(\hat R(t+w)-\hat R(t-w))/(2\alpha)$, by the smallest of $0.02, 0.1, 0.5$ times $\max(t-a)$ that works, and checks $a+G\hat R(t)/\alpha<t$ explicitly. Uniform scaling cannot work, because $\hat R$ is homogeneous of degree 2. The coverage is unchanged (17.7%).

### C.6′ Magnitude differences as edge coordinates (added Oct. 30, second session)

**Observation (ACTIVSg200).** C3 enclosed only 49 of 173 single outages on ACTIVSg200, against 168 of 186 on IEEE 118. The ACTIVSg200 deviations are *smaller* (median max $|\Delta\vartheta|$ 0.011 against 0.028). But the Lipschitz gain $\varrho(|EJ^{-1}|N(|y^L|))$ has median 0.91 against 0.07, and 74% of the remainder majorant sits in the reactive rows.

**Cause.** In the terminal coordinates $(\vartheta,v_f,v_t)$, the reactive part of a line has $v$-curvature $2|\mathrm{Im}\,a|\approx2|b|$ on $v_f^2$ and $|b|$ on $v_fv_t$. These are the reactive losses of the series impedance. Physically they depend on $v_f-v_t$, not on $v_f$: a common rise of both magnitudes changes $Q_f$ only through charging and taps. The absolute-value majorant loses that cancellation, just as rectangular coordinates lost the rotation invariance in C.6.

**Reformulation.** Add one coordinate per branch, $d_b=v_f-v_t$, so that $y=(\Delta\vartheta_b,\Delta v_i,\Delta d_b)$ and $E$ gets one row $e_{v_f}-e_{v_t}$ per branch. Substituting $v_t=v_f-d$,
$$S_f=A(\vartheta)\,v_f^2+B(\vartheta)\,v_fd,\qquad A=\bar a+\bar b e^{j\vartheta},\qquad B=-\bar be^{j\vartheta},$$
and likewise for the to side with $-\vartheta$. Then $A$ is small (charging, tap ratio, and $|b|\,|\Delta\vartheta|$), and the large $|b|$ multiplies $v_fd$. The interval Hessian over $(\vartheta,v,d)$ has entries $|b|v_fv_t\{|\cos\phi|,|\sin\phi|\}$ ($\vartheta\vartheta$), $|b|(v_f+v_t)\{|\sin|,|\cos|\}$ ($\vartheta v$), $|b|v_f\{|\sin|,|\cos|\}$ ($\vartheta d$), $2|\mathrm{Re}/\mathrm{Im}\,A|$ ($vv$), $|b|\{|\cos|,|\sin|\}$ ($vd$) and 0 ($dd$), for P and Q respectively. Over the box,
$$|\mathrm{Re}\,A|\le\min\big(|\mathrm{Re}\,A_0|+|b|\min(2,t_\vartheta),\ |\mathrm{Re}\,\bar a|+|b|\max|\cos\phi|\big),$$
and Im alike, since both bounds are valid. The box for $d$ is $\min(t_d,t_{v_f}+t_{v_t})$.

**Proposition C3′.** For every live branch, side and part, both the terminal-form and the difference-form majorants are valid Taylor bounds on the same remainder, so their minimum is too. Each is nondecreasing in $t$, so the minimum is as well. Taking, per branch, the gradient bound of the form that attains the minimum gives a valid Lipschitz bound. So Theorem C3 holds with $\bar R=\min(\bar R^{\rm term},\bar R^{\rm diff})$ branch by branch. *Proof.* The remainder is one function of $y$ on $\mathrm{range}(E)$. Each form expresses it in consistent coordinates, and the Banach argument of C3 only needs a monotone majorant and a valid Lipschitz bound at the final box. ∎

The a priori layer keeps the terminal form by default (`APriori(form="terminal")`). In a fixed cap box, $d$ near the outage is as large as $v$, and the PSD shift on the extra coordinate costs more than the form saves. Measured on IEEE 118: 109 self-screening elements with the terminal form, 77–85 with the difference form for any cap.

### C.8 Floating-point rounding: from a margin to a computed bound (added Oct. 30, second session)

Until now the enclosures treated computed inverses as exact, and only the containment *tests* allowed a margin (2e-6 against the float32 AC study). Rounding enters a enclosure in three ways:
- the inverse is approximate;
- the residual $F(x)$ is evaluated in floating point;
- the model matrices are formed in floating point.

On larger or more stressed systems each of these grows. This section makes them proved terms and predicts their size.

**Model data.** The doubles are the exact model: the branch stamps read from pandapower's $Y_f,Y_t$, the bus shunts $y_{sh}=\mathrm{diag}(Y)-\sum_b\mathrm{diag}(T_bs_bT_b^\top)$, the injections $S$ and the base point $x_b$. So $Y_{\rm model}=\sum_bT_bs_bT_b^\top+\mathrm{diag}(y_{sh})$ exactly, and $|Y-Y_{\rm model}|\le\mathrm{d}Y$ is computed with its rounding. The model differs from the decimal case file by about $u$ relative, far below data accuracy.

**Arithmetic.** In IEEE double, $\mathrm{fl}(a\circ b)=(a\circ b)(1+\delta)$ with $|\delta|\le u=2^{-53}$. A sum of $k$ products has error at most $\gamma_k\sum|\text{terms}|$, where $\gamma_k=ku/(1-ku)$, in any order (Higham, Sec. 3.1). Adding an exact zero is exact, so $k$ counts nonzero terms. Bounds assembled from nonnegative terms are rounded up by $1+2\gamma$.

**Lemma R1 (approximate inverse).** If $\|I-ZA\|_\infty\le\varepsilon<1$, then $A$ is nonsingular and $|A^{-1}-Z|\le\frac{\varepsilon}{1-\varepsilon}\mathbf 1\hat z^\top$ entrywise, with $\hat z_j=\max_i|Z_{ij}|$. Also $\|A^{-1}b-Zb\|_\infty\le\frac{\varepsilon}{1-\varepsilon}\|Zb\|_\infty$.
*Proof.* $A^{-1}=(I-F)^{-1}Z=Z+\sum_{k\ge1}F^kZ$ and $|(F^kZ)_{ij}|\le\|F\|_\infty^k\hat z_j$. ∎

**Lemma R2 (defect through a Woodbury update).** Let $A'=A-USV^\top$ and $Z'=Z+XPW$, with computed $X=\mathrm{fl}(ZU)=ZU+\mathrm dX$, $W=\mathrm{fl}(V^\top Z)=V^\top Z+\mathrm dW$, and any $P$. With $F=I-ZA$,
$$I-Z'A'=(I+XPV^\top)(F-\mathrm dX\,SV^\top)+X\,R\,V^\top-XP\,\mathrm dW\,A',\qquad R=S-P(I-V^\top XS).$$
*Proof.* Expand, using $ZA=I-F$, $WA=V^\top(I-F)+\mathrm dW\,A$ and $WU=V^\top X-V^\top\mathrm dX+\mathrm dW\,U$. The terms without $\mathrm d$ collect to $-X[S-P(I-V^\top XS)]V^\top$. ∎

When $P\approx M^{-1}$ with $M=S^{-1}-V^\top X$, $R=(I-PM)S$ is a small-matrix residual. When $P=NS$ with $N\approx(I-SV^\top X)^{-1}$ (the bus-local refresh), $R=(I-NC)S$. Rounding in forming $\mathrm{fl}(Z')$ adds $(Z'-\mathrm{fl}(Z'))A'$, bounded by $\gamma_{r^2+3r+2}(|Z|+|X||P||W|)|A'|$. A representation error $A'_{\rm true}-A'$ (SVD of the stamp, rounding of $J$, or of a refreshed block) adds $\mathrm{fl}(Z')(A'_{\rm true}-A')$.

Every term is a product of nonnegative matrices and vectors. So $\|I-Z'A'_{\rm true}\|_\infty=\max(|\cdot|\mathbf 1)$ is bounded with a few matrix–vector products, never an $n^3$ residual. Updates nest: base, then pair, then refresh, or base, then post-$k$ factorization, then partner. The base needs one $n^3$ product, $|\mathrm{fl}(I-ZA)|+\gamma_{k+1}(I+|Z||A|)+|Z|\,\mathrm dA$, where $k$ is the largest number of nonzeros in a column of $A$. Products with an exact zero are exact zeros and adding them is exact, so a sparse $A$ needs $\gamma_{k+1}$, not $\gamma_{n+1}$; on PEGASE 2869 that is a factor 100.

**Theorem C5 (rounding-rigorous enclosures).** Theorems C2′, C2″ and C3 hold for the exact model when computed quantities are replaced by bounds on their exact counterparts:
- **C3:** $G=|EZ_p|\to(1+\gamma)|EZ_p|+r_p(|E|\mathbf 1)\hat z^\top$, with $r_p=\varepsilon_p/(1-\varepsilon_p)$. The prediction error $\mathrm dy=|E|\big(\gamma_n|Z_p||q|+|Z_p|(\mathrm dq+\bar r_0)+r_p\,\hat z\cdot(|q|+\mathrm dq+\bar r_0)\big)$ is added to the radius, where $\bar r_0\ge|f_{\rm model}(x_b)|$ is the base residual. Trigonometric bounds are rounded up by $8u$, and majorants by $1+2\gamma$.
- **C2′/C2″:** the step bound becomes $|Z\,\mathrm{fl}F|+\gamma_n|Z||\mathrm{fl}F|+|Z|\,\Delta\Phi+r\,\hat z\cdot(|\mathrm{fl}F|+\Delta\Phi)$, with $\Delta\Phi=\gamma_{d+12}(|Y||V|+|S|/|V|)+\mathrm dY_p|V|$. The group norms get $+\sqrt2\,r\,\hat z_{\rm group}$. The chord matrix may be any computed matrix, because Lemma R1 relates it to $(Y_p-g'(x_r))^{-1}$.
- **C4:** each input is bounded by its exact counterpart, $G_o$ and $G_0$ as above. The exposures get $\zeta_{o,e}\mathrel{+}=r_0(|E|\mathbf 1)_e\|\hat z^\top|U_o||D^R_o|\|$ and $\eta_{o,i}\mathrel{+}=r_0\hat z_i\||D^L_o||V_o^\top|\mathbf 1\|$. The cross terms $\pi$ get the prediction error. The coupling becomes $\tilde c=c+r_0(\max(L_kR_j,L_jR_k)+\max(L_kR_k,L_jR_j))$, which also covers a computed normalization that is not exactly orthogonal: if $\|D-\Omega\|\le\delta$ and the off-diagonal blocks are at most $c$, then $\|C^{-1}-D^{-1}\|\le c/((1-\delta)(1-\delta-c))\le\tilde c/(1-\tilde c)$ with $\tilde c=c+\delta$.

*Proof.* Lemma R1 gives the entrywise enclosure of every exact inverse. Lemma R2 bounds the defects. The remaining operations are sums of nonnegative terms. ∎

**The margin law (predictions, tested in Sec. 4.5).**
- (M1) *Base defect.* The proved $\varepsilon_0$ is dominated by $|Z|\,\mathrm dJ$ with $\mathrm dJ=\gamma_{d+16}J_{\rm abs}$, where $J_{\rm abs}$ collects the absolute terms $|V||Y||V|$ of the Jacobian and $d$ is the largest bus degree. So $\varepsilon_0\approx\gamma_{d+16}\,\mathrm{cond}_{\rm abs}(J)$ with $\mathrm{cond}_{\rm abs}(J)=\||J^{-1}|J_{\rm abs}\|_\infty$, Skeel's condition number with respect to the perturbation that the rounding of $J$ actually makes. It grows with system size and admittance spread, and toward the nose point. (The ordinary $u\,\mathrm{cond}(J)$ predicts the *float* residual instead, up to the LU growth.)
- (M2) *Pair defect.* $\varepsilon_p\le\varepsilon_0(1+\||XPV^\top|\|_\infty)+O(u)$. Since $XPV^\top=A^{-1}U_OD^RC^{-1}D^LV_O^\top$, the factor is the pair's exposure over $1-c$, which is large only for strongly coupled pairs.
- (M3) *Effect on C3.* To first order the radius moves by at most $\phi/(1-s)$, where $\phi=\max_e(\mathrm dy+r_p(|E|\mathbf1)\,\hat z\cdot\bar R(t))_e$ is the rounding forcing and $s$ the contraction factor. Relative to the radius this is $O(\varepsilon_p\cdot\hat z\cdot\bar R/\rho)$, which is negligible until $\varepsilon_p$ approaches $10^{-3}$, about $u\,\mathrm{cond}\approx10^{-3}$, far from every system here.
- (M4) *Chord tests have a floor.* After the chord iterations converge, the step is pure evaluation noise. No enclosure can be smaller than $\rho_{\rm floor}=\||Z|\Delta\Phi\|/(1-s)\approx\gamma_d\,\mathrm{cond}(A_p;|Y||V|)$. The CIM radius ($\sim10^{-10}$ on IEEE 118) sits at that floor. It scales with system size as the conditioning does, and it is what a fixed safety margin would have to cover.

---

## 4. Results (Oct. 29, 2026)

Scripts: `scripts/`. Results: `data/`. Code: `p6bound.linear.elements`, `p6bound.linear.adjust`, `p6bound.nonlinear.cim`. Tests: `paper3_ac_screening/tests/test_extensions_nonlinear.py`. The suite passes, 28 tests.

### 4.3 Part C: AC

**Formulation.** The base mismatch is 4e-14 and the Jacobian matches finite differences. Branch terms match $\mathcal A-\mathcal A_{-o}$ to 2e-13, the released current matches $-F_{-o}(x_b)$ to 4e-14, and the Woodbury pair solve matches direct solves to 6e-14.

**Theorem C1 prediction confirmed.** With the two-sided normalization, the lossy CIM coupling is below 1 for **every** pair of IEEE 118: median 0.005, p99 0.43, max 0.87 at both loadings. The claim that a non-symmetric model has no a priori bound was an artifact of the one-sided normalization.

**Accuracy against AC (all pairs, $V$ in [0.95, 1.05]).** Linear predictions use $\Delta V=\mathrm{Re}(\bar V\delta)/|V|$. Evaluating $|V_b+\delta|$ instead adds spurious magnitude from angle swings in rectangular coordinates, and turned 1 false flag into 33. The pipeline reproduces the paper's power-mismatch row exactly.

| | Missed / false, λ = 0.8 | λ = 1.0 | Correlation of $\Delta V$, 0.8 / 1.0 | A priori bound |
|---|---|---|---|---|
| CIM (lossy, this work) | 3 / 7 | 3 / 8 | 0.987 / 0.973 | yes (c < 1 on all pairs) |
| Energy model (paper) | 3 / 6 | 3 / 7 | 0.980 / 0.967 | yes |
| Power mismatch (paper; reproduced) | 1 / 0 | 9 / 1 | 0.985 / 0.975 | only with the two-sided normalization (not yet measured) |

**Theorem C2 (base-point majorant)** at λ = 1.0:
- enclosed 58% of pairs;
- 0 containment violations over 1.06e6 bus checks, and none against 200 float64 Newton solutions;
- radius a median 3.2× the true vector error.

Every failure was divergence of the majorant. Contraction held wherever the majorant converged. Failures grow with the size of the deviation, since a large angle swing carries a real current-injection curvature of about $|I|\theta^2$.

**Theorem C2′ (chord iterations with the fixed pair matrix, Woodbury only, plus a componentwise Banach enclosure).**

| λ | Enclosed | Containment violations | Enclosure radius (max bus) |
|---|---|---|---|
| 1.0 | 83.1% | 0 | about 1e-11 p.u. |
| 0.8 | 85.2% | 0 | about 1e-11 p.u. |

No pair without an AC solution was enclosed. The enclosure needs no factorization of the AC Jacobian of the pair. The not enclosed 15–17% are pairs where the fixed base Jacobian contracts too slowly, mainly large reactive swings at PV buses.

Three implementation details matter to the proof:
- the box is inflated along a Perron-type vector, not uniformly;
- the stored AC voltages are float32, so containment against them is checked at float32 precision;
- the float64 checks use reference solves converged to 1e-13.

Floating-point rounding is handled with a margin, not interval arithmetic.

### 4.4 Part C, continued (Oct. 30): every pair enclosed, and a first a priori layer

Scripts: `c6_refresh.py`, `c7_post.py`, `c8_tiers.py`, `c9_polar.py`, `c10_apriori.py`. Code: `CIM.enclose_refresh`, `CIM.enclose_post`, `CIM.enclose_newton`, `p6bound.nonlinear.polar`, `p6bound.nonlinear.apriori`. Tests: 30 pass.

**Tiered AC enclosure, all 15,502 pairs of IEEE 118 (C.5).**

| Tier | λ = 1.0, added | Cumulative | λ = 0.8, added | Cumulative |
|---|---|---|---|---|
| C2′, base chord matrix | 12,884 | 83.11% | 13,205 | 85.18% |
| C2″, bus-local refresh ≤ 64 buses | 2,389 | 98.52% | 2,252 | 99.71% |
| Post-$k$ reference point | 219 | 99.94% | 42 | 99.98% |
| Per-pair factorization | 9 | 99.994% | 3 | 100% |

- The one pair left at λ = 1.0, (57, 63), has no AC solution: Newton fails and the stored AC study agrees.
- There were 0 containment violations in any tier, against the float32 AC study or against float64 Newton solutions.
- The refresh size needed: 8 buses for half of the refreshed pairs, 64 for a fifth.
- The pairs left for the post-$k$ tier contain one of three elements with a large single swing: 173, 89 and 181.

**Edge-space polar enclosure (C.6, Theorem C3), from the linear prediction alone (no iterations).**

| λ | Enclosed | Containment violations | Radius, max bus (median / p99) | Radius / true error (median) |
|---|---|---|---|---|
| 1.0 | 84.3% | 0 | 1.8e-3 / 4.2e-2 | 2.6 |
| 0.8 | 91.8% | 0 | 1.5e-3 / 3.0e-2 | 2.6 |

The rectangular base-point majorant (Theorem C2) enclosed 58%.
- **Failures are a property of single elements.** The remaining pairs are all of the pairs of 14 (λ = 1.0) or 7 (λ = 0.8) elements. The single outages of 18 elements fail C3, and those elements account for 97% of the remaining pairs.
- **Next step 3, done for the polar model.** The two-sided coupling of the polar linear model is below 1 for every pair: median 0.001, max 0.861.
- **Accuracy.** The polar model's screening against AC is 9/1 (λ = 1.0) and 1/0 (λ = 0.8) missed/false, identical to the paper's power-mismatch row, with correlation 0.975 / 0.985.

**A priori layer (C.7, Theorem C4).** Settings: cap box 0.3 rad / 0.1 p.u., split grid $\alpha\in\{0.15,\dots,0.49\}$, profile floor 1% of $\max\zeta_o$.

| λ | Self-screening elements | Pairs bounded a priori | Of self-screening pairs | Containment violations | Bound / per-pair C3 radius (median) | Bound / true error (median) |
|---|---|---|---|---|---|---|
| 1.0 | 109 / 186 | 2,743 (17.7%) | 47% | 0 | 3.4 | 6.9 |
| 0.8 | 120 / 186 | 3,502 (22.6%) | 49% | 0 | 3.4 | 6.9 |

Setup takes 15 s. Checking all 15,502 pairs takes 3 s, with no pair matrix formed. The 7 single-α settings tried on the way (fixed α, no floor) enclosed 0–10%.

Where the losses are, by single-element test on λ = 1.0:
- **exact-Hessian C3:** 168 self-screening elements;
- **convex cap majorant, no amplification:** 144;
- **with the 2× amplification of the convex split:** about 110.

So the convex split and the cap Hessian cost about equally. Among self-screening pairs, the remaining failures come from the scalar condition $4\beta(\kappa+\bar\pi)<1$, in which $\mu_o\approx10^2$ (the dense $G_0$) dominates $\beta$.

**Superposition data (motivating C.7).** For self-screening pairs, the pair radius over the sum of single radii has median 1.00 / 1.10 / 1.28 / 1.92 for $c$ in $[0,10^{-3})$, $[10^{-3},10^{-2})$, $[10^{-2},10^{-1})$ and $[10^{-1},1)$. The p99 is 2.5–3.4 except in the last band (10.6). Remainders superpose like quadratics: the factor 2 from convexity is real, and the coupling $c$ alone does not control the tails.

### 4.5 Robustness across the test systems (Oct. 30, second session)

Scripts: `a5_systems.py`, `b5_systems.py`, `c11_systems.py`, `c12_margin.py`. Code changes: `p6bound.nonlinear.rounding` (new), rigorous modes in `polar`, `cim` and `apriori`, the difference coordinates of C.6′, local branch terms (no per-outage Ybus, no dense $E$), the strict super-solution check of C.7, and heavy-element post-$k$ bases in `CIM.enclose_tiers`. Notebooks 12–17. Tests: 32 pass.

**Samples.**
- **IEEE 118:** all 15,502 non-islanding pairs.
- **ACTIVSg200:** all 14,723 non-islanding pairs among its 173 non-bridge branches. 72 of its 245 branches are radial.
- **PEGASE 1354:** 600 random non-islanding pairs plus 200 *stressed* pairs, the largest linear $|\Delta v|$ among 20,000 candidates.
- **PEGASE 2869:** 150 random plus 50 stressed pairs.

Reference AC solutions are float64 sparse Newton solves. The containment tolerance is $4\times$ the last Newton step (median $10^{-12}$), not a fixed margin. ACTIVSg2000 was not run: its MATPOWER file is not bundled.

**Part A.**

| System | Criteria compared | Violated | Mismatches | Evaluation reduction | Identities A1 / A4 / A3 |
|---|---|---|---|---|---|
| IEEE 118 | all | 211 | 0 | 230× | 7e-14 / 1e-11 / 4e-16 |
| ACTIVSg200 | all | 212 | 0 | 156× | 8e-15 / 8e-15 / 4e-16 |
| PEGASE 1354 | 80 sampled | 52 | 0 | 1,802× | 1e-13 / 8e-14 / 4e-16 |
| PEGASE 2869 | 40 sampled | 30 | 0 | 4,271× | 2e-13 / 2e-13 / 4e-16 |

Every criterion's brute force is independent, so a sample is an exact check of the criteria it covers. The reduction grows with size, as for branches in the paper.

**Part B** (λ = 0.9, ramp 10%).

| System | First contingencies | Agreement with enumeration | Row-evaluation reduction | Witness ≤ B1 bound | Max witness |
|---|---|---|---|---|---|
| IEEE 118 | all 177 | 177/177 | 12× | all | 4 |
| IEEE 118 + shedding | all 177 | 177/177 | 9× | all | 7 |
| ACTIVSg200 | all 173 | 173/173 | 25× | all | 4 |
| PEGASE 1354 | 40 sampled | 40/40 | 3× | 10/10 | 4 |
| PEGASE 1354 + shedding | 40 sampled | 40/40 | 3× | 25/25 | 12 |

On PEGASE 1354 the reduction is only 3×, and the wall time is 9× *slower* than the vectorized enumeration (110 s against 12 s). The Proposition B2 scan visits many rows per iteration on a large meshed system, and it is interpreted. The exactness and the witness bound transfer; the speed does not yet.

**Part C, Theorem C3 (rigorous, with the difference form of C.6′).**

| System | Pairs | Enclosed | Random / stressed | Violations | Radius / true error (median) | Single outages enclosed | Not enclosed pairs with a failing single |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 15,502 | 92.1% | — | 0 | 3.3 | 170/177 | 98% |
| ACTIVSg200 | 14,723 | 60.9% | — | 0 | 5.1 | 138/173 | 93% |
| PEGASE 1354 | 800 | 66.8% | 89.0% / 0% | 0 | 2.8 | 277/300 | 100% (of 45 tested) |
| PEGASE 2869 | 200 | 70.0% | 93.3% / 0% | 0 | 2.7 | 286/300 | 100% (of 41 tested) |

- **Never wrong.** No pair without an AC solution was enclosed on any system.
- **Single elements decide.** The single-outage test predicts C3's failures everywhere.
- **Stressed pairs need the tiers.** C3 starts from the linear prediction, and these pairs are by construction where that prediction moves the most. That is the job of the tiers.
- **Coupling.** The two-sided polar coupling is below 1 for every non-islanding pair (max 0.861, 0.970, 0.526, 0.822). For *islanding* pairs it is not a reliable detector under rounding (C.8, item 5 below).
- **Screening, missed/false** (AC-violated criteria in parentheses): 9/1 (32), 38/14 (110), 12/20 (391), 16/9 (459). ACTIVSg200 is the system where the polar linear model is least accurate (correlation 0.960).

**Part C, Theorem C4 (a priori, cap 0.3 rad / 0.1 p.u., terminal form).**

| System | Elements | Self-screening | Pairs | Bounded a priori | Violations | Bound / C3 radius |
|---|---|---|---|---|---|---|
| IEEE 118 | 177 | 109 | 15,502 | 17.7% | 0 / 300 checked | 3.8 |
| ACTIVSg200 | 173 | 13 | 14,723 | 0.1% | 0 / 11 | 10.6 |
| PEGASE 1354 | 150 sampled | 34 | 11,169 | 4.1% | 0 / 300 | 4.1 |
| PEGASE 2869 | 40 sampled | 12 | 780 | 5.1% | 0 / 40 | 5.3 |

**What decides C4.** An element is self-screening essentially only if its exact single-outage C3 contraction factor $s_o$ is small. On IEEE 118, 96% of the elements with $s_o<0.1$ are self-screening, 14% of those with $0.1\le s_o<0.25$, and none above. On ACTIVSg200 the threshold is lower (every self-screening element has $s_o\le0.04$), and only 32% of the elements have $s_o<0.1$, against 60% on IEEE 118. The split weights multiply $G_o$ by $1/\alpha\ge2$, and the fixed cap box and its PSD shift lose a further system-dependent factor. Neither the difference form in the cap box nor smaller caps help much on ACTIVSg200 (30 self-screening elements at best, 0.4% of pairs). So C4's coverage is predicted by the distribution of single-outage contraction factors. The remedy is the one already listed: per-element cap boxes at the element's own $\tilde t^o$, where the interval Hessian is sharp.

**Part C, tiers (rigorous).**

| System | Pairs | C2′ | C2″ refresh | Post-$k$ | Newton | Not enclosed (of which no AC solution) | Violations | Median radius (p.u.) | CIM $\varepsilon_0$ | Defect $\varepsilon$ max |
|---|---|---|---|---|---|---|---|---|---|---|
| IEEE 118 | 15,502 (all) | 12,882 | 2,415 | 195 | 9 | 1 (1) | 0 | 1.3e-10 | 1.2e-10 | 5.6e-06 |
| ACTIVSg200 | 3,000 (sample) | 2,880 | 117 | 0 | 1 | 2 (2) | 0 | 1.5e-10 | 4.2e-10 | 3.6e-07 |
| PEGASE 1354 | 300 (sample) | 239 | 24 | 14 | 0 | 23 (23) | 0 | 2.0e-08 | 1.8e-07 | 6.8e-05 |
| PEGASE 2869 | 40 (sample) | 27 | 4 | 9 | 0 | 0 (0) | 0 | 1.8e-08 | 7.2e-07 | 2.1e-04 |

Every pair with an AC solution was enclosed on every system, and no pair without one was. The radii are the rounding floor of M4: about $10^{-10}$ p.u. on the small systems and $10^{-8}$ on PEGASE, where admittances reach $3.5\times10^4$ p.u. The PEGASE rows are after the solver-tolerance fix of item 6 below.

**Rounding: the margin law (C.8).**

| System | n (polar) | u cond(J) | u cond_abs(J) | proved eps0 | eps0 / (gamma_{d+16} cond_abs) | float residual | eps_p median / max | eps_p / (eps0 (1 + amp)), max | C3 radius change, median / max | Enclosures lost |
|---|---|---|---|---|---|---|---|---|---|---|
| IEEE 118 | 181 | 9.8e-14 | 6.5e-13 | 2.8e-11 | 1.07 | 1.7e-13 | 1.2e-10 / 7.1e-10 | 0.94 | 3e-08 / 2e-07 | 0 of 40 |
| ACTIVSg200 | 361 | 3.0e-13 | 2.5e-12 | 1.0e-10 | 1.07 | 4.7e-13 | 5.4e-10 / 1.5e-09 | 0.89 | 4e-07 / 1e-05 | 0 of 40 |
| PEGASE 1354 | 2,447 | 3.6e-12 | 2.8e-11 | 1.5e-09 | 1.08 | 2.9e-10 | 4.1e-09 / 1.9e-08 | 0.92 | 5e-06 / 9e-05 | 0 of 20 |
| PEGASE 2869 | 5,227 | 1.4e-11 | 1.2e-10 | 7.6e-09 | 1.29 | 1.6e-09 | 1.9e-08 / 6.2e-08 | 0.74 | 3e-05 / 2e-04 | 0 of 12 |

The table is from `c12_margin.py` at λ = 1.0 (40, 40, 20 and 12 random non-islanding pairs). The C3 coverage figures above came from `c11_systems.py`, which ran before the residual count of C.8 was sharpened from $\gamma_{n+1}$ to $\gamma_{k+1}$. Their bound was up to 10× looser on PEGASE but still valid, so those enclosures stand and are conservative. In that looser run the PEGASE 2869 radius change reached $4\times10^{-4}$ (median) and 0.8% (worst pair), and still no enclosure was lost.

1. **(M1) holds, in corrected form.** The proved base defect is not a fixed multiple of the ordinary $u\,\mathrm{cond}(J)$: their ratio grows from 290 to 540 with size. The dominant term is $|Z|\,\mathrm dJ$, where $\mathrm dJ=\gamma_{d+16}J_{\rm abs}$ and $J_{\rm abs}$ is built from the absolute terms $|V||Y||V|$, which do not cancel the way $J$'s entries do. Measured with Skeel's condition number with respect to $J_{\rm abs}$, $\mathrm{cond}_{\rm abs}=\||J^{-1}|J_{\rm abs}\|_\infty$, the law is tight: $\varepsilon_0=(1.06\text{–}1.30)\,\gamma_{d+16}\,\mathrm{cond}_{\rm abs}$ on all four systems and at every loading swept (λ = 0.6–1.8, PEGASE 0.8–1.2). This is the predictor of the margin. It costs one matrix–vector product with the inverse the method already has. It grows 270× from IEEE 118 to PEGASE 2869.
2. **(M2) holds.** $\varepsilon_p/(\varepsilon_0(1+\||XPV^\top|\|))\le0.94$ for every pair checked, with median 0.55–0.78.
3. **(M3) holds, and shows where the margin starts to matter.** The radius change tracks $\varepsilon_p$: from $3\times10^{-8}$ (IEEE 118) to $3\times10^{-5}$ (PEGASE 2869) in the median, within a factor of about 2–8 of the first-order prediction (the prediction omits the Perron inflation). No enclosure was lost on any system or loading. A enclosure is lost once its contraction slack falls below the rounding forcing, about $\varepsilon_p\,\hat z\cdot\bar R/\rho$. For the slacks seen here that needs $\varepsilon_p\gtrsim10^{-3}$, more than four orders above PEGASE 2869's pair defects. By M1, that means $u\,\mathrm{cond}_{\rm abs}\gtrsim10^{-6}$, or about $10^4$ times PEGASE 2869's conditioning.
4. **(M4) holds.** The rigorous chord radius equals the float radius (the last chord step, about $10^{-10}$, which the float-only enclosure treats as exact) plus about 1–2 times the predicted floor $\||Z|\Delta\Phi\|/(1-s)$. This holds on IEEE 118 and ACTIVSg200 at every loading from 0.6 to 1.8 (floor $3$–$8\times10^{-11}$, radius $1.2$–$2.2\times10^{-10}$), and on PEGASE 1354 at 0.8–1.2. There the floor is $3$–$9\times10^{-9}$ and the radius $7\times10^{-9}$–$2\times10^{-8}$, 70–180 times the float radius. The float-only enclosure would claim $10^{-10}$, smaller than the system's floating-point noise; the floor is the margin a fixed safety factor would have had to guess, and it scales with $\max|Y||V|$ through $\Delta\Phi$.
5. **A fixed margin would have been wrong, not just loose.** In polar coordinates, pairs that island one bus have an exactly singular pair Jacobian. The two-sided coupling reads ≈0 for them, because the collapse direction is scaled by a third singular value of size about $|b|\sin\vartheta$, and rounding hides it. The float C3 enclosure **accepted 9 such pairs** of ACTIVSg200 at λ = 1.2 (radii $10^{-4}$–$10^{-2}$). The rigorous enclosure rejects all of them, with proved defects $10^5$–$10^6$. The studies therefore screen islanding by a graph test, as the paper does, and the rigorous mode is the default.
6. **A fixed solver tolerance was a second hidden margin.** The post-$k$ and Newton tiers solved to $\|F\|<10^{-13}$ and $10^{-12}$. On PEGASE 1354 the current residual cannot go below about $4\times10^{-12}$, the evaluation floor $u\max(|Y||V|)$ with $\max|Y||V|=3.5\times10^4$; even the base point has $\|F\|=4.3\times10^{-12}$. So those tiers never started on PEGASE: in the first runs, 15 of 300 (1354) and 11 of 40 (2869) pairs with an AC solution were left not enclosed. The tolerance is now $\max(\mathrm{tol},64u\max|Y||V|)$, the M4 floor, and the tiers were rerun (table above). Like the margin, the tolerance must scale with the system's admittances.
7. **Loading barely matters at these loadings.** From λ = 0.6 to 1.8 the condition numbers of IEEE 118 and ACTIVSg200 change by less than 15%. The law is driven by system size and admittance spread, not by loading, until the nose.

### 4.6 Next steps

Updated after the cross-system study (Sec. 4.5). Items marked *done* were in the previous list.

1. **C, a stronger a priori layer.** This is the priority, because Sec. 4.5 shows C4's coverage is decided by the distribution of single-outage contraction factors $s_o$, times a fixed-cap-box loss that is larger on ACTIVSg200 (0.1% of pairs) than on IEEE 118 (17.7%).
   - Per-element cap boxes at the element's own $\tilde t^o$, so that the interval Hessian is evaluated where the solution actually is. Then the difference form of C.6′ can pay off a priori, as it already does in C3.
   - An overlap term instead of the convex split; it removes the $1/\alpha\ge2$ amplification that caps $s_o$ at about 0.1.
   - A localized $\mu_o$ instead of the dense $G_0$.
   - Recursion from the post-$k$ base for non-self-screening $k$.
2. **C, the AC-exact search.** Plug C4 into the weak heap of Algorithm 1. Pairs with a non-self-screening element, and the stressed pairs (where C3 enclosed 0% on PEGASE), go to the tiers. Measure the pairs touched against brute force on IEEE 118 and ACTIVSg200.
3. **C, rounding.** (*Done:* Theorem C5 and the margin law.) Open items:
   - Make the a priori layer's rounding treatment second-order-free (C4 uses first-order inflations of each input).
   - Check M3's extrapolation on a system with $u\,\mathrm{cond}_{\rm abs}\gtrsim10^{-9}$, for example ACTIVSg2000 or a PEGASE case near its nose.
4. **C.** (*Done:* a second system, and four in all.) Couplings and C3 on the rectangular power-mismatch model of the paper, for completeness.
5. **B, faster separation.** (*Done:* PEGASE 1354, exact on 40 sampled first contingencies.) The scan must be vectorized: on PEGASE 1354 it uses 3× fewer row evaluations but runs 9× slower than enumeration. Maximum-inner-product bounds on $c^{(k)}_{mj}$ for later iterations.
6. **B.** Voltage rows under adjustment, through $r(u)=Bu$ in the energy model, the CIM or the polar edge model.
7. **A.** (*Done:* PEGASE 1354 and 2869 on sampled criteria.) A streaming brute force over all criteria; generator voltage-control release (A.5) in the energy model and the CIM.
8. **Systems.** ACTIVSg2000 (needs `case_ACTIVSg2000.m`); full PEGASE pair sets for C3, about 1M and 7M pairs, at a few seconds per pair.
