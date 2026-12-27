# 3. The interaction bound and its tightness (Proposition 1, Theorem 1, Fig. 2)

## 3.1 What is being bounded

The pair change splits into the two single changes plus an **interaction term**:
$$\Delta^{kj}_m = \Delta^k_m + \Delta^j_m + \Delta^\times_{kj,m}.$$
The single changes are N-1 quantities. They are known for every element after one factorization and cost nothing per pair. The interaction is the only part that couples $k$ and $j$, so it is the only part that forces a per-pair computation.

If the interaction could be bounded **using only per-element quantities**, then every pair would have an upper bound made of a $k$-term plus a $j$-term. Such a bound can be sorted and searched without listing the pairs (Sec. IV). Proposition 1 gives exactly that, for every pair whose cosine is small.

## 3.2 Proposition 1

> Let $c=c_{kj}$ and $s=(S_k,S_j)$. Then
> $$|\Delta^\times_{kj,m}| \;\le\; \frac{|c|}{\sqrt{1-|c|}}\;\xi_m\,\|s\| \;\le\; \frac{|c|}{\sqrt{1-|c|}}\;\xi_m\,(|S_k|+|S_j|),$$
> and the whole pair change is capped by $|\Delta^{kj}_m| \le \xi_m\sqrt{W_{kj}}$ with $W_{kj}=s^\top C^{-1}s \le \|s\|^2/(1-|c|)$.

### The proof, step by step

1. **Write the interaction in the cycle space.** From eq. (2), the singles are $-\sqrt{b_m}\langle q_m, U s\rangle$. From eq. (4), the pair is $-\sqrt{b_m}\langle q_m, UC^{-1}s\rangle$. So
$$\Delta^\times = -\sqrt{b_m}\,\langle q_m, z\rangle,\qquad z = U(C^{-1}-I)s.$$

2. **Measure $z$ with the Gram matrix.** For any $y$, $\|Uy\|^2 = y^\top U^\top U y = y^\top C y$. Hence
$$\|z\|^2 = s^\top (C^{-1}-I)\,C\,(C^{-1}-I)\,s = s^\top (C^{-1} - 2I + C)\,s .$$

3. **Diagonalize.** $C$ has eigenvalues $\mu=1\pm c$. On each eigenvector, $C^{-1}-2I+C$ acts as $g(\mu)=(1-\mu)^2/\mu$, and
$$g(1-|c|) = \frac{c^2}{1-|c|},\qquad g(1+|c|)=\frac{c^2}{1+|c|}.$$
The larger is $c^2/(1-|c|)$, so $\|z\| \le |c|\,\|s\|/\sqrt{1-|c|}$.

4. **Cauchy–Schwarz.** $|\langle q_m, z\rangle| \le \|q_m\|\,\|z\| = \sqrt{Q_{mm}}\,\|z\|$, and $\sqrt{b_m}\sqrt{Q_{mm}}=\xi_m$. This gives the first inequality.

5. **Separate.** $\|s\| = \sqrt{S_k^2+S_j^2}\le |S_k|+|S_j|$. This gives the second inequality.

6. **The cap.** The same argument with $UC^{-1}s$ instead of $z$ gives $\|UC^{-1}s\|^2 = s^\top C^{-1}s$, which is at most $\|s\|^2/\lambda_{\min}(C) = \|s\|^2/(1-|c|)$.

### Why the square root matters

If you bound eq. (3) entry by entry, using $|d_{mk}|$, $|d_{kj}|$ and so on, you get the constant $|c|/(1-|c|)$, the dotted line in Fig. 2. The projector proof keeps the geometry. The interaction lives in a 2-D subspace of the cycle space where the norms are measured exactly by $C$, and only the square root of the bad eigenvalue enters.

For a weak pair with $|c|\le\varepsilon$ the gap is small, about a factor $1+\varepsilon/2$. For strong pairs it is large: at $|c|=0.9$ the two constants are 2.85 and 9.0.

## 3.3 From Proposition 1 to separable weak scores

For every **weak** pair ($|c_{kj}|\le\varepsilon$), the constant is at most $\omega = \varepsilon/\sqrt{1-\varepsilon}$. So
$$\sigma\Delta^{kj}_m \le \underbrace{\sigma\Delta^k_m + \omega\,\xi_m|S_k|}_{w_k} \;+\; \underbrace{\sigma\Delta^j_m + \omega\,\xi_m|S_j|}_{w_j}\qquad(\text{eq. } (7)).$$

- Each **weak score** $w_k$ depends on one element only.
- There are $|E|$ scores per criterion: the "$|E|$ scores" of the search-effort paragraph.
- The bound of any weak pair is $\sigma f_m + w_k + w_j$, a sum of two sorted lists. This is what lets the search enumerate weak pairs in order of bound **without listing them** ([doc 06](06_best_first_search.md)).

The separable form (second inequality) is what the search needs. The $\ell_2$ form (first inequality) is used for the strong caps and the immunity test.

## 3.4 Theorem 1: the constants are (nearly) the best possible

Fix $\varepsilon$. Let $C_2^*(\varepsilon)$ and $C_1^*(\varepsilon)$ be the smallest constants such that, for every configuration of unit vectors $q_m/\|q_m\|$, $u_k$, $u_j$ with a valid (positive semidefinite) Gram matrix and $|c_{kj}|\le\varepsilon$,
$$|\Delta^\times| \le C_2\,\xi_m\|s\| \quad\text{and}\quad |\Delta^\times|\le C_1\,\xi_m(|S_k|+|S_j|).$$

> **Theorem 1.** $C_2^* = \dfrac{\varepsilon}{\sqrt{1-\varepsilon}}$ exactly, and $\dfrac{\varepsilon}{\sqrt{1-\varepsilon^2}}\le C_1^*\le\dfrac{\varepsilon}{\sqrt{1-\varepsilon}}$.

**The extremal configuration for $C_2^*$.**
- Take $c=\varepsilon$ and $s = (1,-1)/\sqrt2$, the eigenvector of $C$ for the small eigenvalue $1-c$.
- Then $z = U(C^{-1}-I)s = \frac{c}{1-c}\,Us$, and $\|Us\|^2 = 1-c$.
- Aim the monitored branch straight along it: $q_m/\|q_m\| = Us/\sqrt{1-c}$.
- Then $\langle q_m/\|q_m\|, z\rangle = \frac{c}{1-c}\sqrt{1-c} = c/\sqrt{1-c}$, which is the upper bound.

Physically: the two outages carry equal and opposite stress, and the monitored branch sits exactly on the loop direction where they reinforce.

**For $C_1^*$.** Take $c_{mk}=0$, $c=\varepsilon$, $c_{mj}=\sqrt{1-\varepsilon^2}$ and $S_j=0$. This is the four-bus pattern of Fig. 1, with $m$ blind to $k$ and $j$ idle. It gives the lower bound $\varepsilon/\sqrt{1-\varepsilon^2}$.

The upper and lower bounds differ by the factor
$$\frac{\varepsilon/\sqrt{1-\varepsilon}}{\varepsilon/\sqrt{1-\varepsilon^2}} = \sqrt{\frac{1-\varepsilon^2}{1-\varepsilon}} = \sqrt{1+\varepsilon}.$$
This is the "within a factor $\sqrt{1+\varepsilon}$ of the best possible" of the abstract. At the default $\varepsilon=0.02$ it is 1.01.

**What Theorem 1 does not say.** The extremal configurations are valid unit-vector geometries. It is not proved that a network with positive susceptances realizes them exactly. Fig. 2 shows they are nearly realized in practice.

## 3.5 Fig. 2: the bound against real triples

For about 15,000 random triples $(k,j,m)$ per system (`paper1_linear_bounding_sets/results/resid_l2_*.json`), Fig. 2 plots $|\Delta^\times|/(\xi_m\|s\|)$ against $|c_{kj}|$. Every point lies below the solid curve $|c|/\sqrt{1-|c|}$.

| System | Triples | Largest ratio to the bound | Share of sampled pairs with $\lvert c\rvert>0.1$ | Median $\lvert c\rvert$ |
|---|---|---|---|---|
| IEEE 118 | 14,857 | 0.998 | 7.0% | 8e-4 |
| ACTIVSg200 | 12,261 | 0.999 | 12.3% | 1e-2 |
| PEGASE 1354 | 15,916 | 0.999 | 0.75% | 2e-5 |
| PEGASE 2869 | 17,495 | 0.65 | 0.27% | 5e-7 |

How to read the table:
- **The envelope touches the curve.** The upper envelope follows the bound closely, and on three systems some triple comes within 0.2% of it. The constant cannot be lowered much for real networks either.
- **PEGASE 2869 is lower because of sampling, not the bound.** Its 0.65 means only that a uniform sample of 17,495 out of 7.2 million pairs contains almost no strongly coupled pairs: only 0.27% have $|c|>0.1$. The near-extremal triples exist but were not sampled.

## 3.6 Why this matters for the search

- **Pairs with $|c|\le\varepsilon$ need no individual treatment.** Their interaction is a few percent of the stress, and it is absorbed into per-element scores.
- **The few strongly coupled pairs are handled one by one.** There are few of them by Theorem 2 ([doc 04](04_coupling_budget_and_multibranch.md)), and each gets its own cap from the $\ell_2$ form or the energy cap.
- **Tightness means the scores are as small as possible.** Any smaller $\omega$ would make the search unsound for some geometry, and any larger $\omega$ would only make it evaluate more pairs.
