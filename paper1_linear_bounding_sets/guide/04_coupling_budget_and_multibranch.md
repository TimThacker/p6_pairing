# 4. How many pairs are strongly coupled, and elements that trip several branches (Theorem 2, Sec. III-D)

## 4.1 Why a count is needed

The search treats weak pairs ($|c_{kj}|\le\varepsilon$) collectively, through separable scores, and strong pairs ($|c_{kj}|>\varepsilon$) individually, each with its own cap. That is efficient only if strong pairs are rare. Theorem 2 shows they must be, because the cycle space has a fixed total size that every element's couplings share.

## 4.2 Theorem 2: the coupling budget

> For every non-bridge $k$:
> $$\sum_{j\ne k}\kappa_{kj}\,(1-\Phi_{jj}) = \Phi_{kk}.$$
> Consequently, for $\varepsilon,\delta\in(0,1)$,
> $$\Big|\{(k,j):\kappa_{kj}>\varepsilon^2,\ 1-\Phi_{jj}\ge\delta\}\Big| < \frac{n-1}{\varepsilon^2\delta}.$$

**Proof idea.**
1. **Projector identity.** Since $Q^2=Q$, row $k$ of $Q^2$ gives $\sum_j Q_{jk}^2 = Q_{kk}$.
2. **Rewrite the terms.** Each term is $Q_{jk}^2 = \kappa_{kj}Q_{kk}Q_{jj}$, because $\kappa=c^2$. Dividing by $Q_{kk}$ gives $\sum_j \kappa_{kj}Q_{jj} = 1$, where the $j=k$ term contributes $Q_{kk}$.
3. **Move the self-term.** With $Q_{jj}=1-\Phi_{jj}$ this becomes $\sum_{j\ne k}\kappa_{kj}(1-\Phi_{jj}) = 1 - Q_{kk} = \Phi_{kk}$.
4. **Count.** Every counted pair contributes more than $\varepsilon^2\delta$ to the left side of some row $k$, and the right sides add up to $\sum_k\Phi_{kk}\le\mathrm{tr}\,\Pi = n-1$.

**Reading the identity.** Each element $k$ has a coupling budget of $\Phi_{kk}\le1$. It spends that budget on partners $j$ in proportion to $\kappa_{kj}$, weighted by how much $j$ lies on loops ($1-\Phi_{jj}$).
- **Partners on loops are costly.** An element cannot be strongly coupled to many partners that each lie on many loops.
- **Nearly radial partners are cheap.** Partners with $1-\Phi_{jj}<\delta$ hardly use the budget, so they escape the count.

## 4.3 How the count behaves in practice

The identity holds to rounding on every system: the largest error is $3\times10^{-12}$ (`budget_max_err` in `paper1_linear_bounding_sets/results/results_*.json`). The count is valid but loose, by a factor of 50 to 100.

On the two small systems it is even vacuous, because many partners are nearly radial and escape the $\delta$ condition. The actual strong-pair numbers (`strong_counts` in `paper1_linear_bounding_sets/results/results_*.json`) are:

| System | $\varepsilon=0.01$ | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | All pairs |
|---|---|---|---|---|---|---|---|
| IEEE 118 | 3,990 | 2,949 | 1,807 | 1,086 | 557 | 265 | 15,576 |
| ACTIVSg200 | 7,254 | 5,594 | 3,143 | 1,784 | 814 | 475 | 14,878 |
| PEGASE 1354 | 45,262 | 28,082 | 13,568 | 6,904 | 2,920 | 1,515 | 1,021,735 |
| PEGASE 2869 | 145,418 | 88,029 | 40,540 | 20,323 | 8,505 | 4,512 | 7,233,306 |

- **Large systems.** Strong pairs are rare on the large systems: 2.7% (PEGASE 1354) and 1.2% (PEGASE 2869) at $\varepsilon=0.02$. This is why the search scales.
- **Small systems.** On IEEE 118 and ACTIVSg200 they are 19% and 38% at $\varepsilon=0.02$, because a small network has few loops and many short branches. The search still wins there, but by less.

Notebook 05 checks the identity numerically, plots each element's budget split across its partners, and compares the count with the actual numbers.

## 4.4 Elements that trip several branches (Sec. III-D)

Some contingency elements remove several branches at once, for example a breaker-to-breaker section or a double-circuit tower. Let element $k$ remove the branch set $K$, with disjoint sets for different elements. The single-branch geometry generalizes with no new proof:

| Single branch | Multi-branch element |
|---|---|
| $u_k = q_k/\sqrt{Q_{kk}}$ | $U_k = Q_{:,K}\,Q_{KK}^{-1/2}$ (orthonormal columns, since $Q$ is a projector: $U_k^\top U_k=I$) |
| $S_k = f_k/\sqrt{b_kQ_{kk}}$ | $s_k = Q_{KK}^{-1/2}W_{KK}^{-1/2}f_K$, with $S_k=\|s_k\|$ |
| $c_{kj}=\langle u_k,u_j\rangle$ | $c_{kj}=\|U_k^\top U_j\|_2$, the cosine of the smallest principal angle between the two cycle-space subspaces |
| $C = [1\ c;\ c\ 1]$ | $C = [I\ G;\ G^\top\ I]$ with $G=U_k^\top U_j$ |

The eigenvalues of this $C$ are $1\pm\sigma_i(G)$ and possibly 1, so the smallest is $1-c_{kj}$. Every step of the proof of Proposition 1 goes through with $|c|$ replaced by $c_{kj}$.

**Check.** On about 3,900 random pairs of two-branch elements in each of the three smaller systems, the largest ratio of interaction to bound was 0.998.

**Principal angles, intuitively.** Two subspaces can be partly aligned in one direction and orthogonal in others. The smallest principal angle is the angle between their most aligned pair of directions. It is the worst case for amplification, because $C^{-1}$ blows up along that direction first.
