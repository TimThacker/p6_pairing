# 9. Adjustment between contingencies and the Helly witness bound (Sec. VI, Theorem 6, Sec. VIII-F)

## 9.1 Why adjustment changes the problem

NERC P6 allows system adjustments after the first contingency, before the second. The adjustments can be generation redispatch, phase-shifter angles, interruption of firm transfers or load interruption. Two consequences:

- **Order matters.** The adjustment is chosen knowing $k$ but not $j$, so $(k,j)$ and $(j,k)$ are different sequences.
- **One adjustment must cover every second contingency.** The adjustment $u$ after $k$ is chosen once, before $j$ is known. The question for each first contingency is therefore: is there a single $u$ that makes **every** second contingency acceptable?

## 9.2 The model (eq. (12)–(13))

After $k$, the controls $u$ lie in a polyhedron $U_k$ defined by ramp limits, unit limits and power balance. Let $H$ be the PTDF of the controls, and $H^{(k)}=H+d_{:,k}H_{k,:}$ its post-$k$ version. The post-$k$ flows are $f^k+H^{(k)}u$, and after the second outage $j$
$$f^{k,u,j}_m = f^{k,u}_m + d^{(k)}_{mj}f^{k,u}_j,\qquad d^{(k)}_{mj}=\frac{d_{mj}+d_{mk}d_{kj}}{1-\kappa_{kj}},$$
which is the LODF of $j$ in the post-$k$ network. With a cost vector $\gamma$ (load interruption carries a large penalty), the problem for $k$ is the linear program
$$\min_{u\in U_k}\ \gamma^\top u\quad\text{s.t.}\quad \sigma f^{k,u,j}_m\le R_m\quad\forall j\ne k,\ m,\ \sigma .$$

**How it is solved.** The problems decouple over first contingencies, and each is solved by **constraint generation**:

1. **Solve with the rows found so far.** This gives a candidate $u$.
2. **Find the most violated row at that $u$.** The rows over $j$ are pair values in the post-$k$ network. That network's cycle-space projector is the rank-one downdate $Q-q_kq_k^\top/Q_{kk}$, so Algorithm 1 applies unchanged.
3. **Add that row and repeat.** Rows the search never reaches are **proven** safe at that $u$ by the bounds.

## 9.3 Theorem 6: how many second contingencies decide a first contingency

Let $d=\dim\mathrm{aff}\,U_k$, the number of independent control directions. With 54 generators and the balance constraint, $d=53$. Adding 99 interruptible loads gives $d=152$.

> **(i)** If (13) is infeasible, some set of at most $d+1$ rows is infeasible together with $U_k$.
>
> **(ii)** If (13) is feasible, some set of at most $d$ rows gives the same optimal value together with $U_k$.

**(i) is Helly's theorem.** Each row $\{u:\sigma f^{k,u,j}_m\le R_m\}$ cuts $U_k$ in a convex set inside the $d$-dimensional affine hull. Helly's theorem says that if every $d+1$ of these convex sets have a common point, then all of them do. Turned around: if all rows together are infeasible, some $d+1$ of them already are.

**(ii) is KKT plus Carathéodory.** At an optimal vertex, the KKT conditions write the projection of $-\gamma$ onto the direction space of $\mathrm{aff}\,U_k$ as a conic combination of the active row normals and the active constraints of $U_k$. Carathéodory's theorem reduces any conic combination in $d$ dimensions to at most $d$ vectors. The reduced multipliers still certify optimality of the same vertex for the reduced program.

**What the theorem gives and what it does not.**
- **Failure needs few second contingencies.** A failure of $k$ can always be shown with at most $d+1$ of them: the **witness**.
- **So does the cost.** The adjustment cost is fixed by at most $d$ of them.
- **Passing still needs all rows.** It does **not** reduce the work of showing that $k$ **passes**: every row must be checked at the chosen $u$. That is what the search does, by bounds.

## 9.4 Passing alone is not passing together

With a common adjustment, passing implies passing pair by pair, but not the other way round. The paper's one-dimensional example:

- **The control set** is $U_k=[-1,1]$, so $d=1$.
- **Second contingency A** is acceptable only if $u\ge\tfrac12$.
- **Second contingency B** is acceptable only if $u\le-\tfrac12$.

Each passes alone (choose $u=1$ or $u=-1$), but no single $u$ satisfies both. The witness of the failure is {A, B}: $d+1=2$ rows, exactly the Helly bound. Notebook 10 draws this and a two-dimensional version, and runs the deletion filter.

## 9.5 The IEEE 118 study (Sec. VIII-F)

**Setup.**
- **Controls.** The 54 generators, each limited to ±10% of its capacity (the ramp limit).
- **Objective.** The total redispatch in MW.
- **Load interruption.** A second run adds load interruption at the 99 load buses, at 1,000 per MW.
- **Witnesses.** For a **secured** first contingency, the witness is the set of second contingencies whose rows carry nonzero multipliers. For a **failed** one, it is an irreducible infeasible subsystem found by Chinneck's deletion filter.

**Results** (`paper1_linear_bounding_sets/results/redispatch_*.json`; `pass0` = passes without adjustment, `pass_rd` = secured by adjustment):

| $\lambda$ | Pass without adjustment | Secured by redispatch | Fail (redispatch only) | Fail (with load interruption) | Largest witness, redispatch only (secured / failed) | Largest witness with interruption |
|---|---|---|---|---|---|---|
| 0.8 | 100 | 54 | 23 | 4 | 3 / 1 | 5 / 2 |
| 0.9 | 69 | 70 | 38 | 7 | 4 / 3 | 7 / 1 |
| 1.0 | 44 | 65 | 68 | 17 | 4 / 4 | 8 / 2 |

**Reading the table.**
- **Witnesses are tiny.** No first contingency needed more than **4** second contingencies to decide it with redispatch only, against a Helly bound of 54. With load interruption the largest witness was **8**, against 153. In practice, one to four second contingencies decide each first contingency.
- **Common adjustment matters.** Five first contingencies at $\lambda=1.0$ fail with a common adjustment, although each second contingency in the witness passes on its own. Pair-by-pair checking would wrongly pass them.
- **Load interruption rescues most failures.** All but 4, 7 and 17 failures were secured, with at most 144 MW interrupted.
- **The rest are ramp-limited.** Every first contingency is secured **with** unrestricted ramping.

**Limits of the study.** It covers one system and one ramp model. The adjustment is restricted to the DC model, and only thermal rows are included.
