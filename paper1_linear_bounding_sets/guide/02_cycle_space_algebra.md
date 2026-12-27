# 2. Outage algebra in the cycle space (paper Sec. III-A)

This section is **known** algebra that the paper cites rather than proves:
- distribution factors and the compensation formula (Güler et al. 2007; Kaiser et al. 2020);
- the transfer-current projector (Lyons 2003);
- the cycle-space form of the pair change (Ronellenfitsch et al. 2017).

It is explained in detail here because every new result in the paper is a statement about this geometry. Notebooks 01 and 02 show each object on small networks and on IEEE 118.

## 2.1 The DC network

- **Network.** $n$ buses and branches $\ell$ with susceptance $b_\ell>0$.
- **Incidence matrix $A$.** Row $\ell$ is $a_\ell^\top$, with $+1$ at the from bus and $-1$ at the to bus.
- **Laplacian.** $W=\mathrm{diag}(b_\ell)$ and $L=A^\top W A$, the weighted Laplacian.
- **Flows.** With angles $\theta$, the flows are $f = WA\theta$ and the nodal injections are $P = A^\top f = L\theta$.
- **Rank.** $L$ is singular, with rank $n-1$ for a connected network. One bus (the slack) is grounded, and $L^+$ denotes the pseudo-inverse, or equivalently the inverse of the grounded Laplacian padded with zeros.

**Connected, not "mesh".** The theory needs only a connected network. A branch that is not on any cycle (a *bridge*, see 2.4) is allowed: it simply cannot be a contingency element, because removing it islands part of the network.

## 2.2 PTDF and LODF

**PTDF.** The branch-to-branch power transfer distribution factor is
$$\Phi_{mk} = b_m a_m^\top L^+ a_k .$$
It is the change of flow on $m$ per unit of power injected at the from bus of $k$ and withdrawn at its to bus.

**LODF.** Removing branch $k$ is equivalent to keeping it and injecting a transfer $t$ across its terminals that exactly cancels its post-outage flow. That transfer satisfies $t = f_k + \Phi_{kk} t$, so $t = f_k/(1-\Phi_{kk})$, and the line outage distribution factor is
$$d_{mk} = \frac{\Phi_{mk}}{1-\Phi_{kk}},\qquad \Delta^k_m = d_{mk} f_k \quad(\text{eq. } (2)).$$

## 2.3 The transfer-current projector Π and the cycle-space projector Q

$\Phi$ is not symmetric, but a diagonal rescaling makes it so:
$$\Pi = W^{1/2} A L^+ A^\top W^{1/2},\qquad \Pi_{mk} = \Phi_{mk}\sqrt{b_k/b_m}.$$

**Π is an orthogonal projector.** It is symmetric, and
$$\Pi^2 = W^{1/2}A L^+ (A^\top W A) L^+ A^\top W^{1/2} = W^{1/2} A L^+ L L^+ A^\top W^{1/2} = \Pi .$$
Its range is the range of $W^{1/2}A$, the space of (scaled) flows that are driven by bus angles. Its trace equals its rank, $n-1$. In probability, $\Pi$ is the transfer-current matrix of the random spanning tree measure: $\Pi_{kk}$ is the probability that a uniform weighted spanning tree contains $k$ (Lyons 2003).

**Q projects onto the weighted cycle space.** $Q = I-\Pi$ is the orthogonal complement: the scaled flows with **zero injection everywhere**, $A^\top W^{1/2} x = 0$. These are circulations around loops. Every scaled flow vector splits uniquely into a potential-driven part (range of Π) and a circulation part (range of Q).

**The diagonal measures how much a branch is on loops.**
$$Q_{kk} = 1-\Pi_{kk} = 1-\Phi_{kk}\in[0,1).$$
- $Q_{kk}$ near 1: $k$ lies on many short, stiff loops. Its flow has plenty of alternative paths.
- $Q_{kk}$ near 0: $k$ is almost a bridge. The alternative paths are long or weak.
- $Q_{kk}=0$ exactly: $k$ is a bridge.

Because $Q$ is a projector, $\sum_k Q_{kk} = \mathrm{tr}\,Q = |\text{branches}| - (n-1)$, the number of independent loops. The diagonal is the *cycle budget* of the network, shared among the branches. Theorem 2 builds on this.

## 2.4 Bridges and non-bridges

- **Bridge.** A branch whose removal disconnects the network: a radial feeder, a single tie to a generator, or a transformer to a radial pocket. For a bridge $\Phi_{kk}=1$, $Q_{kk}=0$, and the LODF denominator vanishes. Physically, all of the flow on $k$ has nowhere else to go. Bridges are excluded from the contingency set $E$, though they are still monitored.
- **Non-bridge.** A branch that lies on at least one cycle. Removing it leaves the network connected, and its flow redistributes around its loops.

On the test systems the bridge counts are 9 (IEEE 118), 72 (ACTIVSg200), 561 (PEGASE 1354) and 778 (PEGASE 2869).

## 2.5 The three quantities of eq. (1)

Let $q_k = Q e_k$, the column of $Q$ for branch $k$, so $\|q_k\|^2 = Q_{kk}$. Define:

| Symbol | Formula | Name | Meaning |
|---|---|---|---|
| $c_{kj}$ | $\dfrac{Q_{kj}}{\sqrt{Q_{kk}Q_{jj}}}$ | cycle-space cosine | Cosine of the angle between $q_k$ and $q_j$: how strongly the two branches share loops. $c=0$ means their loop structures are orthogonal. $\lvert c\rvert\to1$ means they lie on the same loops and act as one element. |
| $\xi_m$ | $\sqrt{b_m Q_{mm}}$ | cycle exposure | How much branch $m$ can be affected by any outage at all. A radial monitored branch has $\xi_m=0$: no outage elsewhere can change its flow (in DC). |
| $S_k$ | $\dfrac{f_k}{\sqrt{b_k Q_{kk}}}$ | outage stress | The flow that must be redistributed, measured against the loop capacity available to absorb it. Heavy flow on a nearly radial branch gives a large stress. |

With these, the single-outage change of eq. (2) factors into three pieces:
$$\Delta^k_m = d_{mk} f_k = -\,\xi_m\; c_{mk}\; S_k .$$
In words: the change on $m$ is the exposure of $m$, times the alignment of $m$ with $k$ in the cycle space, times the stress of $k$.

*Check.* $d_{mk}f_k = \dfrac{\Phi_{mk}}{Q_{kk}}f_k = -\dfrac{Q_{mk}\sqrt{b_m/b_k}}{Q_{kk}}f_k = -\sqrt{b_mQ_{mm}}\cdot\dfrac{Q_{mk}}{\sqrt{Q_{mm}Q_{kk}}}\cdot\dfrac{f_k}{\sqrt{b_kQ_{kk}}}$, using $\Pi_{mk}=-Q_{mk}$ for $m\ne k$.

## 2.6 The pair formula and its cycle-space form

The compensation argument with two transfers gives eq. (3), for $m\notin\{k,j\}$:
$$\Delta^{kj}_m = \frac{(d_{mk}+d_{mj}d_{jk})f_k + (d_{mj}+d_{mk}d_{kj})f_j}{1-\kappa_{kj}},\qquad \kappa_{kj}=d_{kj}d_{jk}.$$

Normalize the two columns, $u_k = q_k/\sqrt{Q_{kk}}$ and $u_j = q_j/\sqrt{Q_{jj}}$, and stack them as $U=[u_k\;u_j]$. Then

$$\Delta^{kj}_m = -\sqrt{b_m}\,\langle q_m,\; U C^{-1} s\rangle,\qquad C = U^\top U = \begin{bmatrix}1 & c\\ c & 1\end{bmatrix},\quad s=\begin{bmatrix}S_k\\ S_j\end{bmatrix}\quad(\text{eq. } (4)).$$

How to read this:

- **The pair acts through a 2-dimensional subspace.** The pair can only change flows through $\mathrm{span}(u_k,u_j)$, the plane spanned by the two outages' loop shadows.
- **$C^{-1}$ decodes the stresses in a non-orthogonal basis.** $C$ has eigenvalues $1-|c|$ and $1+|c|$. When the two outages are nearly aligned ($|c|\to1$), $C$ is nearly singular and $C^{-1}$ amplifies the component of $s$ along the eigenvector for $1-|c|$ by $1/(1-|c|)$.
- **The single outages are the special case $C=I$.** If $c=0$, the pair change is exactly the sum of the single changes. The interaction term is entirely due to $C^{-1}-I$.
- **Symmetry.** The formula is symmetric in $(k,j)$, so without adjustment only unordered pairs need study.

## 2.7 κ is the squared cosine

$$\kappa_{kj} = d_{kj}d_{jk} = \frac{\Phi_{kj}\Phi_{jk}}{Q_{jj}Q_{kk}} = \frac{\Pi_{kj}^2}{Q_{kk}Q_{jj}} = \frac{Q_{kj}^2}{Q_{kk}Q_{jj}} = c_{kj}^2 .$$

Kaiser, Strake and Witthaut (2020) identified $\sqrt{\kappa_{kj}}$ as the predictor of collective effects between two failures. The paper's observation is that this predictor is exactly the absolute cosine between two unit vectors in the cycle space. That turns an empirical predictor into geometry, and the bounds of Sec. III follow from it.

- $\kappa_{kj}=1$ exactly when $u_k=\pm u_j$, which happens exactly when $\{k,j\}$ is a cut set (together they island the network).
- $\kappa_{kj}=0$ when the two branches share no loop, and then the pair is exactly the sum of the singles.

## 2.8 What the notebooks show

- **Notebook 01** builds Π and Q for a grid and for a random network with a radial tail. It shows:
  - the eigenvalues of Π are exactly 0 and 1, with trace $n-1$;
  - $\Pi_{kk}=1$ marks bridges;
  - a heat map of $Q$;
  - the decomposition of a flow vector into its range-Π and range-Q parts.
- **Notebook 02** draws $u_k$, $u_j$ and $q_m$ as vectors, sweeps the cosine, shows that $\kappa=c^2$ holds to machine precision on IEEE 118, and plots the distribution of $|c_{kj}|$ over all IEEE 118 pairs. Most pairs are nearly orthogonal, which is why the search works.
