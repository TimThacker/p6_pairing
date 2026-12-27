# 12. Glossary and notation

## Terms

| Term | Meaning |
|---|---|
| **N-1-1** | Loss of one element, then system adjustment, then loss of a second element. NERC TPL-001 category P6. This paper treats only branch elements. |
| **Element** / contingency element | Something that can be outaged: here a branch (transmission circuit or transformer), or a set of branches that trip together. |
| **Branch term** | A branch's additive contribution to the system matrix, which is removed when the branch is out. In DC it is $b_oa_oa_o^\top$: low rank, and nonzero only at the branch's terminals. It replaces the older working word "stamp". |
| **Bridge** | A branch whose removal disconnects the network: $\Phi_{kk}=1$ and $Q_{kk}=0$. It lies on no cycle. Bridges are monitored but are not contingency elements. |
| **Non-bridge** | A branch on at least one cycle. Removing it leaves the network connected. |
| **Islanding pair** | A pair of non-bridges that together disconnect the network: $\kappa_{kj}=1$, a cut set. Excluded, with the numerical test $1-\kappa<10^{-9}$. |
| **Criterion** | One monitored quantity with a direction: a branch flow $(m,\sigma)$, or a bus voltage limit (low or high). |
| **Violated criterion** | A criterion whose worst pair exceeds its rating or voltage limit. |
| **Violating pair** | A pair that violates at least one criterion. |
| **Bounding set** (Def. 1) | A set of pairs containing a worst pair of every violated criterion, in every study case. |
| **Minimum bounding set $S^*$** | The smallest bounding set: one maximizer per violated criterion, or a minimum hitting set of the tie sets. |
| **Tie set** | All pairs that attain a criterion's worst value (within $10^{-9}$ relative). |
| **Envelope set** | A minimum hitting set over several study cases at once. |
| **Evaluation** | One exact pair value at one monitored branch or bus. The unit of work. |
| **Bound computation** | One weak score or one strong cap. |
| **Weak / strong pair** | $\lvert c_{kj}\rvert\le\varepsilon$ / $>\varepsilon$. Weak pairs are bounded by separable scores. Strong pairs get individual caps. |
| **Weak score** $w_k$ | A per-element upper-bound contribution: $\sigma\Delta^k_m+\omega\xi_m\lvert S_k\rvert$ for thermal, and the AM–GM form for voltage. There are $\lvert E\rvert$ scores per criterion. |
| **Cap** $b(p)$ | An individual upper bound for a strong pair. |
| **Heap / pop** | A priority queue that returns its largest entry first. To pop is to take that top entry out. A pair is evaluated only when popped. |
| **Immune criterion** | A criterion that the bounds alone show no pair can violate (eq. (8)). |
| **Instance optimal** | No algorithm that uses the same information can evaluate fewer pairs on that instance. |
| **ε (coupling parameter)** | Splits weak from strong. It changes the work, never the answer. Default 0.02. |
| **λ (loading factor)** | Scales all injections. Ratings are fixed. |
| **Low-rank outage model** (Def. 2) | A symmetric positive definite system matrix whose outages subtract low-rank branch terms, with the released injection in the term's range. |
| **Collapse** (of a pair, in a linear model) | $H_{-O}$ is not positive definite: islanding in DC, or past the linearized nose point in the energy model. It is detected by the inertia of $K_O$. |
| **Energy model** | The low-rank outage model built from the lossless network energy in rectangular coordinates (Sec. V-B). |
| **Power-mismatch linearization** | One Newton step on $S(x)-S^{\rm spec}$. It is accurate but not symmetric, and has no a priori bound. Called the "rev3 linearized model" in older notes. |
| **Decoupled model** | $B''\Delta V=\Delta Q$. It is symmetric, but its released injection lies outside the branch term. |
| **Witness** (Sec. VI) | The few second contingencies that decide a first contingency: an IIS if it fails, the rows with nonzero multipliers if it is secured. |
| **IIS** | Irreducible infeasible subsystem: an infeasible set of rows that becomes feasible if any one row is removed. |

## Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $A$, $a_\ell$ | Signed incidence matrix and its row for branch $\ell$ | Sec. II |
| $W=\mathrm{diag}(b)$, $L=A^\top WA$ | Branch susceptances and the Laplacian | Sec. II |
| $\Phi_{mk}$ | Branch-to-branch PTDF | Sec. III-A |
| $d_{mk}$ | LODF, $\Phi_{mk}/(1-\Phi_{kk})$ | Sec. III-A |
| $\Pi$, $Q=I-\Pi$ | Transfer-current projector and cycle-space projector | Sec. III-A |
| $c_{kj}$ | Cycle-space cosine (DC), or $\lVert G_{kj}\rVert$ (low-rank) | eq. (1), Sec. V-A |
| $\kappa_{kj}=d_{kj}d_{jk}=c_{kj}^2$ | Kaiser et al.'s collective-effect predictor | Sec. III-A |
| $\xi_m=\sqrt{b_mQ_{mm}}$ | Cycle exposure of the monitored branch | eq. (1) |
| $S_k=f_k/\sqrt{b_kQ_{kk}}$ | Outage stress | eq. (1) |
| $\Delta^k_m$, $\Delta^{kj}_m$, $\Delta^\times_{kj,m}$ | Single change, pair change, interaction | eqs. (2)–(5) |
| $C$, $U$, $s$ | Gram matrix of the outage directions, the directions themselves, the stress vector | eq. (4) |
| $W_{kj}=s^\top C^{-1}s$ | Energy cap | Prop. 1 |
| $\omega$ | Weak-score constant: $\varepsilon/\sqrt{1-\varepsilon}$ (DC), $\varepsilon/(1-\varepsilon)$ (low-rank) | eq. (7), Sec. V-B |
| $C_1^*, C_2^*$ | Best separable / $\ell_2$ constants | Thm. 1 |
| $R_m$ | Rating | Sec. II, VIII |
| $H$, $U_o$, $\Sigma_o$, $z_o$ | System matrix, branch-term factor, branch-term signature, released-injection coordinates | Def. 2 |
| $K_O=\Sigma_O^{-1}-U_O^\top H^{-1}U_O$ | The small matrix of a pair | Thm. 4 |
| $D_o$, $\Omega_o$ | $\lvert K_{oo}\rvert^{-1/2}$ and $\mathrm{sign}(K_{oo})$ | Sec. V-A |
| $s_o$, $\gamma_o$, $G_{kj}$ | Outage stress, exposure and coupling block (low-rank) | Sec. V-A |
| $\mathcal W(x)$, $w(x)$ | Energy function and network energy | eq. (11) |
| $J_0$, $T$ | Lossless polar Jacobian; derivative of $(\theta,\ln\lvert V\rvert)$ with respect to $z$ | Prop. 3 |
| $U_k$ (Sec. VI) | Polyhedron of allowed adjustments after $k$ | eq. (13) |
| $d=\dim\mathrm{aff}\,U_k$ | Number of independent control directions | Thm. 6 |
| $\eta$, $\vartheta$, $h$, $t^*$ | Newton step length, affine-covariant Lipschitz constant, Kantorovich quantity, guaranteed radius | eq. (14) |

Note that $U$ is used for two different things: the outage directions of eq. (4), and the adjustment polyhedra $U_k$ of Sec. VI. The meaning is always clear from context.
