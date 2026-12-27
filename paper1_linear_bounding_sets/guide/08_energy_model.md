# 8. The energy model: a symmetric linear AC model with voltage magnitudes (Sec. V-B, Proposition 3)

## 8.1 Why a new voltage model was needed

DC power flow has no voltage magnitudes. The two usual linear voltage models were tried first (rev3). Both are "exact" in the sense that the search reproduces their brute force, but each lacks one of the three properties of [doc 07](07_low_rank_outage_models.md), so neither supports an a priori interaction bound.

| Model | Symmetric $H\succ0$? | Branch term PSD? | Released injection in its range? | Consequence |
|---|---|---|---|---|
| **Power-mismatch linearization** (one Newton step on $F(x)=S(x)-S^{\rm spec}$, rectangular) | **No.** Its Jacobian is a non-orthogonal rescaling of the energy Hessian, not symmetric even when lossless | — | yes | The one-sided coupling $\lVert\Gamma\rVert$ has median 0.41 and is ≥ 1 for **25%** of IEEE 118 pairs. No a priori separation is possible, so every pair's 8×8 system had to be solved first |
| **Decoupled $B''$** ($B''\Delta V=\Delta Q$ on PQ buses) | yes | yes | **No.** The released reactive injection has a common part at both terminals (charging and reactive losses) that lies outside the branch term | Extra η terms in the bound. It misses about half of the AC violations, and its correlation with AC is only 0.77–0.84 |
| **Energy model** (this section) | yes (Prop. 3) | yes for series elements, indefinite with charging | **yes** | Theorems 4–5 apply. Accuracy against AC is similar to the power-mismatch linearization |

**Why rectangular coordinates.** In polar coordinates $(\theta,|V|)$ the network power terms are trigonometric. The Hessian of a branch's contribution then depends on the operating point (it picks up first-order terms), so it is neither constant nor semidefinite, and the released injection is not in its range. In rectangular coordinates $x=(e,f)$, $V=e+\mathrm jf$, the network part is an **exact quadratic form**, so every branch contributes a constant Hessian.

## 8.2 Construction

**Step 1: a Hermitian network matrix.** Start from $Y_{\rm bus}$:
- replace every series admittance $y$ by $\mathrm j\,\mathrm{Im}\,y$;
- remove all conductances (bus $G_s$ and transformer magnetizing $G$).

Call the result $Y_0$. Then $B=-\mathrm jY_0$ is Hermitian, even with phase shifters, whose off-diagonal entries become complex conjugates.

**Step 2: the network energy.**
$$w(x) = -\tfrac12 V^{\mathsf H}BV,$$
a real quadratic form in $x$. Branch $o$ contributes $\tfrac12 b_o|V_f/\tau_o-V_t|^2$ through its series element (positive semidefinite, rank 2 in $(e,f)$) and a nonpositive term through its charging.

**Step 3: the energy function.**
$$\mathcal W(x) = w(x) - \sum_{i\ne r}P_i\,\theta_i(x) - \sum_{i\in\rm PQ}Q_i\ln|V_i| \qquad(\text{eq. } (11)),$$
where $r$ is the slack and $P_i+\mathrm jQ_i = V_i\overline{(Y_0V)_i}$ is evaluated at the solved AC base $x_b$. These are the AC injections with each bus's base conductance losses held as fixed injections.

- **The base is a critical point.** Differentiating, $\partial\mathcal W/\partial\theta_i$ and $\partial\mathcal W/\partial\ln|V_i|$ are exactly the active and reactive mismatches of the lossless network. So the AC base $x_b$ is a critical point of $\mathcal W$: it solves the lossless power flow with those fixed injections. This was checked to $6\times10^{-10}$ by finite differences on IEEE 118.
- **Bus-local Hessians.** The bus terms have the 2×2 Hessians used in the code (`p6bound.linear.energy.hess_theta`, `hess_lnr`). With $r^2=e^2+f^2$:
$$\nabla^2\theta = \frac{1}{r^4}\begin{bmatrix}2ef & f^2-e^2\\ f^2-e^2 & -2ef\end{bmatrix},\qquad \nabla^2\ln r = \frac{1}{r^4}\begin{bmatrix}f^2-e^2 & -2ef\\ -2ef & e^2-f^2\end{bmatrix}.$$

**Step 4: voltage-controlled buses.** A PV bus carries the constraint $|V_i|=V_i^{\rm set}$.
- Its free coordinate is the displacement along the circle $|V_i|=V^{\rm set}_i$, the tangent direction $(-f_i,e_i)/|V_i|$.
- The Lagrange multiplier of $\tfrac12(|x_i|^2-V_i^2)$ at the base is $\mu_i=-Q_i/V_i^2$, which adds $\mu_iI_2$ to that bus's Hessian block.
- Let $P$ be the basis of free coordinates: $(\Delta e_i,\Delta f_i)$ at PQ buses and the tangent at PV buses.
- The system matrix is $H=P^\top\nabla^2\mathcal L(x_b)P$.

**Step 5: outages.** Removing outage set $O$ replaces $\mathcal W$ by $\mathcal W-\sum_{o\in O}w_o$. One Newton step on its stationarity conditions from $x_b$ is
$$H_{-O}\,\Delta z = P^\top\sum_{o\in O}K_o x_b ,$$
because:
- $w_o$ is a homogeneous quadratic, so $\nabla w_o(x)=K_ox$ with a constant $K_o$;
- the constraint gradients are normal to the tangent space, so they drop out after projecting with $P$.

Factoring $K_o=\bar U_o\Sigma_o\bar U_o^\top$ and setting $U_o=P^\top\bar U_o$ and $z_o=\bar U_o^\top x_b$ puts the model in the class of Definition 2. The released injection $U_o\Sigma_oz_o = P^\top K_ox_b$ lies in the range of the branch term **by construction**, which is property 3.

**Step 6: monitored quantities.**
- **Voltage magnitude at PQ bus $i$.** $\Delta|V_i| = \mathrm{Re}(\bar V_i\,\Delta V_i)/|V_i|$, a linear functional of $\Delta z$.
- **Branch flows.** The linearized active and reactive branch flows give thermal criteria in the same model. DC remains the better thermal model (Sec. VIII-H).

## 8.3 Proposition 3: when is H positive definite?

> $H=T^\top J_0T$, where $J_0$ is the Jacobian of the lossless mismatches with respect to $(\theta_i)_{i\ne r}$ and $(\ln|V_i|)_{i\in\rm PQ}$ at $x_b$, and $T$ is the (nonsingular) derivative of those coordinates with respect to $z$. Hence $H\succ0$ exactly when $J_0\succ0$, and $H$ is singular exactly where the lossless power-flow Jacobian is.

**Why $J_0$ is symmetric.** In $(\theta,\ln|V|)$ coordinates the PV constraints simply fix coordinates. The gradient of $\mathcal W$ is the mismatch vector, so the mismatch Jacobian $J_0$ **is** the Hessian of $\mathcal W$, which is symmetric. On IEEE 118 the numerical asymmetry is $10^{-8}$.

**Why the congruence.** At a critical point, the Hessian of the Lagrangian on the tangent space transforms as a bilinear form under a change of chart. First-derivative terms vanish because the gradient is zero there. $T$ is nonsingular because $V\ne0$.

**What it means.**
- **Positive definiteness holds up to the nose point.** The inertia of $H$ can change only where $H$ is singular. Along a loading path that starts at a positive definite point, $H\succ0$ therefore holds up to the first saddle-node bifurcation of the lossless power flow, the nose of the PV curve.
- **It is checked per case.** The smallest eigenvalue of $H$ was 0.198 (IEEE 118), 0.149 (ACTIVSg200), 0.092 (PEGASE 1354), 0.027 (PEGASE 2869) and 0.011 (ACTIVSg2000) at $\lambda=1.0$.
- **Collapse in the linear model means the same thing.** A pair with $H_{-O}$ indefinite has stepped past the linearized nose point. That is why the inertia test of Theorem 4 flags pairs that have no AC solution.

Notebook 08 verifies $H=T^\top J_0T$ numerically on IEEE 118.

## 8.4 Line charging: two variants

- **Charging removed with the line** (the physical outage, used in the paper). The branch term has a negative-definite charging part, so $\Sigma_o$ is indefinite. $c_{kj}<1$ is then **checked** a priori rather than guaranteed (Theorem 5 Part 2 still holds when it is).
- **Series only** (charging left connected). The branch terms are PSD and Theorem 5 Part 1 applies.

Both variants were run. In `paper1_linear_bounding_sets/results/eres_*_ch.json` versus `_ser.json`, the search matched brute force in both. PEGASE 1354 has no branch charging in its pandapower data, so the two coincide there.

## 8.5 Results for the class conditions (Sec. VIII-G)

**Structure and the a priori bound** (`paper1_linear_bounding_sets/results/eres_*_ch.json`, `paper1_linear_bounding_sets/results/etable_summary.json`, $\lambda=1.0$):

| System | min eig $H$ | median $c_{kj}$ | 99th pct $c_{kj}$ | pairs with $c\ge1$ | pairs flagged by inertia | worst bound ratio |
|---|---|---|---|---|---|---|
| IEEE 118 | 0.198 | 0.004 | 0.42 | 0 | 0 | 0.963 |
| ACTIVSg200 | 0.149 | 0.014 | 0.56 | 0 | 0 | 0.962 |
| PEGASE 1354 | 0.092 | 0.0007 | 0.08 | 1 | 1,428 (branch 75 with its 1,427 pairs, plus pair 430+431) | 0.9998 |
| ACTIVSg2000 | 0.011 | 0.003 | 0.07 | 12 | 12 | 0.9993 |
| PEGASE 2869 | 0.027 | 0.0004 | 0.03 | 0 | 0 | 0.9999996 |

- **Bound check.** Theorem 5 was checked on every remaining pair at every PQ bus, about $2.4\times10^{10}$ pair–bus combinations. No violation exceeded rounding. The only two exceedances are on PEGASE 2869, at $10^{-13}$ p.u., for pairs with $c\approx10^{-16}$ (`paper1_linear_bounding_sets/study/chk2869.py`).
- **Pair formula.** Theorem 4(ii) agreed with a direct solve of eq. (9) to $10^{-15}$.
- **$c\ge1$ only for flagged pairs.** Every pair with $c\ge1$ was also flagged by the inertia test.
- **Flagged pairs have no AC solution.** For every flagged outage, Newton's method from the base fails in AC (`paper1_linear_bounding_sets/results/coll2000.json`).

## 8.6 Why only 3–28% of pairs are ever solved

The voltage search needs the pair's small system (Theorem 4(ii)) only when it **evaluates** a pair, which happens when the pair is popped. The weak scores and couplings need only entries of $H^{-1}$ and single-outage quantities, which are N-1 data. The search caches each solved pair (one 8×8 solve gives all buses), and the column "Solved" in Table II is the share of pairs it ever had to solve:

| System | Pairs solved |
|---|---|
| IEEE 118 | 28% |
| ACTIVSg200 | 5% |
| PEGASE 1354 | 18% |
| ACTIVSg2000 | 3% |
| PEGASE 2869 | 12% |

A model without an a priori bound, such as the power-mismatch linearization, has to solve every pair first, just to know which pairs are weak.

## 8.7 What the energy model is not

- **Not lossless AC.** It is one Newton step on a lossless energy function from the lossy AC base. The base losses are frozen as injections.
- **Not a bound on AC voltages.** Against AC it misses 6 of 53 voltage violations on IEEE 118 over two loadings (Table III, [doc 10](10_ac_certificates_and_gaps.md)). Its errors are mostly conservative: 13 false flags, and it **overstates** the near-collapse pair that the other models understate.
- **Not lossy.** A lossy version would not be symmetric, and a bound for it is open. A possible route is a sector (numerical-range) bound, with angle $\arctan(\max r/x)$, but it is unproven.
