# 7. Low-rank outage models (Sec. V-A, Definition 2, Theorems 4 and 5)

## 7.1 The idea: what the DC proofs actually use

The DC proofs of Sec. III do not need the Laplacian as such. They use three properties:

1. **The system matrix is symmetric positive definite.** The grounded Laplacian is.
2. **Each outage subtracts a low-rank, positive semidefinite branch term.** In nodal analysis the system matrix is a sum of branch terms: $L=\sum_o b_o a_o a_o^\top$. The **branch term** of branch $o$ is $b_oa_oa_o^\top$. It is low rank (rank 1 in DC), nonzero only in the rows and columns of the branch's terminals, and removed from the sum when the branch is out.
3. **The injection released by an outage lies in the range of its branch term.** In DC, removing $o$ releases the injection $f_oa_o = a_o\,b_o\,(a_o^\top\theta)$, which is a multiple of $a_o$.

Sec. V isolates these properties into a class of models, proves the pair formula and a separable bound for the whole class, and then constructs a member with voltage magnitudes (Sec. V-B, [doc 08](08_energy_model.md)).

## 7.2 Definition 2

> A **low-rank outage model** consists of:
> - a symmetric $H\succ0$ in $\mathbb R^{n\times n}$ (the system matrix);
> - for each element $o$, a branch term $U_o\Sigma_oU_o^\top$, with $U_o\in\mathbb R^{n\times r_o}$ and $\Sigma_o$ diagonal and nonsingular;
> - a vector $z_o\in\mathbb R^{r_o}$.
>
> After outage set $O$, the state change solves
> $$H_{-O}\,\Delta z^O = U_O\Sigma_Oz_O,\qquad H_{-O}=H-U_O\Sigma_OU_O^\top .$$
> Monitored quantities are linear functionals $\ell^\top\Delta z$. The branch terms are **semidefinite** if every $\Sigma_o\succ0$.

| | DC model | Energy model |
|---|---|---|
| $H$ | grounded Laplacian | Hessian of the energy function on the free coordinates |
| $U_o$ | $a_o$ (slack column removed) | eigenvectors of the branch's Hessian, projected onto the free coordinates |
| $\Sigma_o$ | $b_o$ | eigenvalues of the branch's Hessian (rank ≤ 4) |
| $z_o$ | $a_o^\top\theta$ (angle difference) | $\bar U_o^\top x_b$ (base voltages in the branch's directions) |
| $\ell$ for branch $m$ / bus $i$ | $b_m a_m$ | $\mathrm{Re}(\bar V_i\,\cdot)/\lvert V_i\rvert$ on bus $i$'s coordinates |
| Multi-branch element | the sum of the terms of the branches it removes | same |

The right-hand side $U_O\Sigma_Oz_O$ is property 3, built into the definition.

## 7.3 Theorem 4: the pair formula and the collapse test

Let
$$K_O = \Sigma_O^{-1}-U_O^\top H^{-1}U_O,$$
a small matrix of order $r_k+r_j$: 2 in DC, at most 8 in the energy model.

> **(i)** $\mathrm{In}(K_O) = \mathrm{In}(\Sigma_O)+\mathrm{In}(H_{-O}) - (n,0,0)$. So $H_{-O}\succ0$ exactly when $K_O$ has the inertia of $\Sigma_O$, and $H_{-O}$ is singular exactly when $K_O$ is.
>
> **(ii)** If $K_O$ is nonsingular, $\Delta z^O = H^{-1}U_OK_O^{-1}z_O$.

**What "inertia" means.** $\mathrm{In}(M)=(n_+,n_-,n_0)$ counts the positive, negative and zero eigenvalues of a symmetric matrix. By Sylvester's law of inertia it is unchanged by congruence, $M\mapsto T^\top MT$ with $T$ nonsingular.

**Proof of (i): Haynsworth's inertia formula.** Consider the bordered matrix
$$N=\begin{bmatrix}H & U_O\\ U_O^\top & \Sigma_O^{-1}\end{bmatrix}.$$
Block elimination can go two ways:
- **Eliminate $H$ first.** The Schur complement is $\Sigma_O^{-1}-U_O^\top H^{-1}U_O = K_O$, so $N$ is congruent to $\mathrm{diag}(H,K_O)$.
- **Eliminate $\Sigma_O^{-1}$ first.** The Schur complement is $H-U_O\Sigma_OU_O^\top = H_{-O}$, so $N$ is congruent to $\mathrm{diag}(H_{-O},\Sigma_O^{-1})$.

Both are congruent to $N$, so they have the same inertia. Use $\mathrm{In}(H)=(n,0,0)$ and $\mathrm{In}(\Sigma^{-1})=\mathrm{In}(\Sigma)$.

**Proof of (ii): the Woodbury identity.**
$$H_{-O}\,H^{-1}U_OK_O^{-1}z_O = U_O\Sigma_O(\Sigma_O^{-1}-U_O^\top H^{-1}U_O)K_O^{-1}z_O = U_O\Sigma_Oz_O .$$

**Why it matters.**
- **The pair costs one small solve.** $H^{-1}U_o$ is precomputed for each element (an N-1 quantity), and a pair needs one solve of order $r_k+r_j$.
- **The collapse test is free.** Whether the pair makes the model indefinite (DC: islanding; energy model: passing a saddle-node of the linearized model) is decided by counting eigenvalue signs of the **same** small matrix, with no $n\times n$ factorization. In the energy model, a "collapsed" pair is one where one Newton step from the base meets a singular or indefinite Hessian. Every pair the test flagged on PEGASE 1354 and ACTIVSg2000 also had no AC Newton solution from the base.

## 7.4 Normalization: the general cosine, stress and exposure

For an element with $H_{-o}\succ0$, diagonalize $K_{oo}=V_o\Lambda_oV_o^\top$ and define
$$D_o = V_o|\Lambda_o|^{-1/2}V_o^\top,\qquad \Omega_o = V_o\,\mathrm{sign}(\Lambda_o)\,V_o^\top .$$
For a semidefinite branch term $\Omega_o = I$, because $K_{oo}\succ0$ when $\Sigma_o\succ0$ and $H_{-o}\succ0$. Then define:

| General | Definition | DC special case |
|---|---|---|
| Outage stress | $s_o = D_oz_o$ | $S_o = f_o/\sqrt{b_oQ_{oo}}$ |
| Exposure of functional $\ell$ | $\gamma_o = D_oU_o^\top H^{-1}\ell$ | $-\xi_m c_{mo}$ |
| Coupling block | $G_{kj} = -D_kU_k^\top H^{-1}U_jD_j$ | $c_{kj}$ (a scalar) |
| Coupling | $c_{kj}=\lVert G_{kj}\rVert_2$ | $\lvert c_{kj}\rvert$, the cycle-space cosine |

Notes on the DC column:
- **Stress.** In DC, $K_{oo}=1/b_o-a_o^\top L^{-1}a_o = Q_{oo}/b_o$, so $D_o=\sqrt{b_o/Q_{oo}}$, and $s_o=\sqrt{b_o/Q_{oo}}\,(f_o/b_o)=S_o$.
- **Exposure.** It can be checked directly: the single change is $\gamma_o s_o=-\xi_m c_{mo}S_o=\Delta^o_m$.

With these, $D_OK_OD_O = C = \begin{bmatrix}\Omega_k & G_{kj}\\ G_{kj}^\top & \Omega_j\end{bmatrix}$, and
$$\ell^\top\Delta z^o = \gamma_o^\top\Omega_os_o,\qquad \ell^\top\Delta z^{kj} = \gamma^\top C^{-1}s,\quad \gamma=(\gamma_k,\gamma_j),\ s=(s_k,s_j).$$
This is eq. (4) again, with $C$ playing the role of the Gram matrix.

## 7.5 Theorem 5: coupling and interaction

> Let $H_{-k},H_{-j}\succ0$ and $c=c_{kj}$.
> 1. If both branch terms are semidefinite and $H_{-kj}\succ0$, then $c<1$.
> 2. If $c<1$, then $H_{-kj}$ is nonsingular and for every functional $\ell$
> $$|\ell^\top(\Delta z^{kj}-\Delta z^k-\Delta z^j)|\le\frac{c}{1-c}\|\gamma\|\|s\|,\qquad |\ell^\top\Delta z^{kj}|\le\frac{\|\gamma\|\|s\|}{1-c}.$$
> 3. No smaller constant than $c/(1-c)$ holds for all $\gamma$ and $s$.

**Proof walk-through.**

1. **Part 1.** By Theorem 4, $H_{-kj}\succ0$ gives $C\succ0$. A positive definite matrix $[I\ G;G^\top\ I]$ has $\|G\|<1$: otherwise, with unit $x,y$ such that $x^\top Gy=-\|G\|\le-1$, the vector $(x,y)$ gives $x^\top x+2x^\top Gy+y^\top y=2-2\|G\|\le0$.
2. **Part 2.**
   - **Factor.** Let $\Omega=\mathrm{diag}(\Omega_k,\Omega_j)$, which is symmetric and orthogonal, and let $\tilde G$ be the off-diagonal part of $C$. Then $C=\Omega(I+\Omega\tilde G)$ with $\|\Omega\tilde G\|=c<1$.
   - **Invert by Neumann series.** $\|C^{-1}\|\le1/(1-c)$.
   - **Isolate the interaction.** The interaction term is $\gamma^\top(C^{-1}-\Omega)s = -\gamma^\top(I+\Omega\tilde G)^{-1}\Omega\tilde G\,\Omega s$, whose magnitude is at most $\frac{c}{1-c}\|\gamma\|\|s\|$.
3. **Part 3.** With $\Omega=I$, take $\gamma=s$ equal to a unit eigenvector of $C$ for the eigenvalue $1-c$. Then $\gamma^\top(C^{-1}-I)s = \frac{1}{1-c}-1=\frac{c}{1-c}$ exactly.

### Why DC gets c/√(1−c) and the general class only c/(1−c)

Compare the two constants for the same $c$: $c/\sqrt{1-c}$ is smaller.

- **DC.** The system matrix is **exactly** the sum of its branch terms, $L=\sum_ob_oa_oa_o^\top$. That makes the normalized branch directions $u_o$ unit vectors in one inner-product space (the cycle space), with Gram matrix $C$ and the monitored functional as another vector in the same space. Proposition 1 uses this Gram structure: it measures $z$ with $C$ itself and applies Cauchy–Schwarz to $q_m$. The same structure gives the coupling budget of Theorem 2.
- **General class.** $H$ exceeds the sum of its branch terms by an indefinite matrix. In the energy model these are the load and voltage-control terms and the shunts; on IEEE 118 the remainder has smallest eigenvalue −2.1. Then $\gamma$ and $s$ are not tied to $C$ by a Gram representation, and Part 3 shows $c/(1-c)$ is the right constant.

Notebook 07 shows both regimes side by side, and the energy model's worst observed ratios (0.96 on the small systems, up to 0.9999996 on PEGASE 2869) confirm that the constant is nearly reached.

## 7.6 Indefinite branch terms

When an outage removes a line together with its charging, the branch term has a negative part (charging is a capacitive, negative-definite contribution), so $\Sigma_o$ is indefinite.

- **Part 1 of Theorem 5 no longer guarantees $c<1$.**
- **Part 2 still applies whenever $c<1$.** The coupling $c_{kj}=\|G_{kj}\|$ is computed **before** the pair is solved, from N-1 quantities only, so this is known a priori.
- **Pairs with $c\ge1$ are treated as strong with an infinite cap**, which means they are always evaluated. On the test systems $c\ge1$ occurred only for pairs that the collapse test also flagged.

## 7.7 The separable bound for the voltage search

Theorem 5 bounds the interaction by a product $\|\gamma\|\|s\|$, which is not a sum of a $k$-term and a $j$-term. The AM–GM inequality fixes that. For every $t>0$,
$$\|\gamma\|\|s\| \le \tfrac12\big(t\|\gamma\|^2+\|s\|^2/t\big) = \sum_{o\in\{k,j\}}\tfrac12\big(t\|\gamma_o\|^2+\|s_o\|^2/t\big),$$
with equality at $t=\|s\|/\|\gamma\|$. So for weak pairs ($c_{kj}\le\varepsilon$) the voltage weak score is
$$w_o = s\,\Delta V^o_i + \frac{\omega}{2}\big(t_i\|\gamma_o\|^2+\|s_o\|^2/t_i\big),\qquad \omega=\frac{\varepsilon}{1-\varepsilon}.$$

- **Any $t_i>0$ is valid.** The implementation chooses $t_i$ per bus from the 20 elements with the largest single impacts, which balances the two terms where it matters (`p6bound.linear.energy.Searcher.search`).
- **The strong caps are the two bounds of Theorem 5.**
- **The base value is zero**, because voltage criteria are written as changes against a margin.
